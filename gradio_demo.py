import ast
import os
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from functools import lru_cache
from argparse import Namespace
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw

from gaussian_renderer import render
from scene import GaussianModel, Scene
from utils.studio_video import VIDEO_FPS, render_camera_video


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS_ROOT = os.path.join(PROJECT_ROOT, "datasets")
OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "output")
BASE_MODEL_DIR = "stage1"
BASE_ITERATION = 30000
STYLE_ITERATION = 30800
VALID_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
SAM2_CHECKPOINT = os.path.join(PROJECT_ROOT, "pre_models/sam2/checkpoints/sam2.1_hiera_small.pt")
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"

def rel_to_project(path):
    if not path:
        return "not found"
    if isinstance(path, dict):
        path = path.get("path") or path.get("name") or str(path)
    try:
        return os.path.relpath(path, PROJECT_ROOT)
    except ValueError:
        return path


def file_value_to_path(file_value):
    if isinstance(file_value, dict):
        return file_value.get("path") or file_value.get("name") or ""
    return file_value or ""


def has_scene_inputs(path):
    has_images = os.path.isdir(os.path.join(path, "images"))
    has_colmap = os.path.isdir(os.path.join(path, "sparse"))
    has_blender = os.path.isfile(os.path.join(path, "transforms_train.json"))
    has_transforms = os.path.isfile(os.path.join(path, "transforms.json"))
    return has_blender or (has_images and (has_colmap or has_transforms))


def discover_scene_choices():
    choices = []

    def walk(path, rel_parts):
        if rel_parts and has_scene_inputs(path):
            choices.append(os.path.join(*rel_parts))
            return
        if len(rel_parts) >= 3:
            return
        try:
            entries = sorted(os.scandir(path), key=lambda entry: entry.name)
        except OSError:
            return
        for entry in entries:
            if entry.name.startswith(".") or entry.name == "styles":
                continue
            if entry.is_dir(follow_symlinks=False):
                walk(entry.path, rel_parts + [entry.name])

    walk(DATASETS_ROOT, [])
    return choices


def find_scene_point_cloud(model_path, preferred_iteration=None):
    if preferred_iteration is not None:
        preferred = os.path.join(model_path, "point_cloud", f"iteration_{preferred_iteration}", "point_cloud.ply")
        if os.path.isfile(preferred):
            return preferred, preferred_iteration

    point_cloud_root = os.path.join(model_path, "point_cloud")
    candidates = []
    try:
        for name in os.listdir(point_cloud_root):
            if not name.startswith("iteration_"):
                continue
            try:
                iteration = int(name.split("_", 1)[1])
            except ValueError:
                continue
            ply_path = os.path.join(point_cloud_root, name, "point_cloud.ply")
            if os.path.isfile(ply_path):
                candidates.append((iteration, ply_path))
    except OSError:
        return "", None

    if not candidates:
        return "", None
    iteration, ply_path = max(candidates, key=lambda item: item[0])
    return ply_path, iteration


SCENE_CHOICES = discover_scene_choices()
DEFAULT_SCENE = next(
    (scene for scene in ("llff/flower", "llff/horns", "tandt/m60", "in2n/face") if scene in SCENE_CHOICES),
    SCENE_CHOICES[0] if SCENE_CHOICES else "",
)


def source_path_for(scene_name):
    if scene_name and scene_name not in SCENE_CHOICES:
        raise ValueError("Choose a scene from the dataset list.")
    return os.path.join(DATASETS_ROOT, scene_name)


def base_model_path_for(scene_name):
    return os.path.join(OUTPUT_ROOT, scene_name, BASE_MODEL_DIR)


def style_model_path_for(scene_name, mode):
    run_name = "local_style_gradio" if mode == "local" else "style_gradio"
    return os.path.join(OUTPUT_ROOT, scene_name, run_name)


def mask_dir_for(scene_name):
    return os.path.join(style_model_path_for(scene_name, "local"), "tracked_2d_masks")


def list_scene_images(scene_name):
    image_dir = os.path.join(source_path_for(scene_name), "images")
    try:
        return sorted([name for name in os.listdir(image_dir) if name.endswith(VALID_IMAGE_EXTS)])
    except OSError:
        return []


def first_frame_image(scene_name):
    image_names = list_scene_images(scene_name)
    if not image_names:
        return make_placeholder_image(), ""
    path = os.path.join(source_path_for(scene_name), "images", image_names[0])
    return Image.open(path).convert("RGB"), path


def mask_cache_ready(scene_name):
    image_names = list_scene_images(scene_name)
    mask_dir = mask_dir_for(scene_name)
    if not image_names or not os.path.isdir(mask_dir):
        return False, 0, len(image_names)
    mask_count = sum(1 for name in image_names if os.path.isfile(os.path.join(mask_dir, f"mask_{name}")))
    return mask_count >= len(image_names), mask_count, len(image_names)


def resolve_base_assets(scene_name):
    scene_name = (scene_name or DEFAULT_SCENE).strip()
    source_path = source_path_for(scene_name)
    model_path = base_model_path_for(scene_name)
    ply_path, iteration = find_scene_point_cloud(model_path, preferred_iteration=BASE_ITERATION)
    missing = []
    if not has_scene_inputs(source_path):
        missing.append(f"dataset not found or incomplete: {rel_to_project(source_path)}")
    if not ply_path:
        missing.append(f"base point cloud not found under {rel_to_project(os.path.join(model_path, 'point_cloud'))}")
    return Namespace(
        scene_name=scene_name,
        source_path=source_path,
        model_path=model_path,
        point_cloud_path=ply_path,
        iteration=iteration,
        missing=missing,
    )


def check_mask_and_scene_status(scene_name, mode):
    assets = resolve_base_assets(scene_name)
    lines = [
        f"Scene: {assets.scene_name}",
        f"Dataset: {rel_to_project(assets.source_path)}",
        f"Base model: {rel_to_project(assets.model_path)}",
        f"Base point cloud: {rel_to_project(assets.point_cloud_path)}",
    ]
    if assets.missing:
        lines.append("Status: missing " + "; ".join(assets.missing))
    elif mode == "local":
        ready, mask_count, image_count = mask_cache_ready(assets.scene_name)
        lines.append(f"Local masks: {mask_count}/{image_count} in {rel_to_project(mask_dir_for(assets.scene_name))}")
        lines.append("Status: ready" if ready else "Status: generate masks before local style")
    else:
        lines.append("Status: ready for global style")
    return "\n".join(lines)


def make_placeholder_image():
    img = Image.new("RGB", (960, 540), color="#2b2c33")
    draw = ImageDraw.Draw(img)
    draw.text((24, 24), "No scene loaded", fill="#b0b3b8")
    return img


def draw_points_and_mask(image, points=None, labels=None, mask=None):
    base = image.convert("RGBA")
    if mask is not None:
        mask_img = Image.fromarray((mask.astype(np.uint8) * 150), mode="L").resize(base.size, Image.Resampling.NEAREST)
        color = Image.new("RGBA", base.size, (0, 220, 170, 0))
        color.putalpha(mask_img)
        base = Image.alpha_composite(base, color)

    draw = ImageDraw.Draw(base)
    radius = max(5, min(base.size) // 120)
    for point, label in zip(points or [], labels or []):
        x, y = int(point[0]), int(point[1])
        fill = "#16d17f" if int(label) == 1 else "#ff4d5d"
        outline = "#ffffff"
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill, outline=outline, width=2)
    return base.convert("RGB")


def model_config(model_dir):
    config = Path(model_dir, "cfg_args")
    if not config.is_file():
        return {}
    call = ast.parse(config.read_text(), mode="eval").body
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "Namespace":
        raise ValueError(f"Unexpected configuration in {config}")
    return {item.arg: ast.literal_eval(item.value) for item in call.keywords
            if item.arg in {"mode", "sh_degree", "images", "resolution", "white_background"}}


def saved_style(scene, mode):
    root = Path(OUTPUT_ROOT, scene)
    for folder in (Path(style_model_path_for(scene, mode)), root / mode, root / "style"):
        ply, _ = find_scene_point_cloud(folder, STYLE_ITERATION)
        if ply and model_config(folder).get("mode", "global" if folder.name == "style" else mode) == mode:
            return ply
    return None


def workspace(scene, mode, load):
    assets = resolve_base_assets(scene)
    state, original, stylized = None, None, None
    view_count = 0
    message = "Load the selected scene."
    if load and not assets.missing:
        try:
            base = assets.point_cloud_path
            style = saved_style(scene, mode)
            selected = dict(scene=scene, mode=mode, base=base, style=style)
            original, stylized, view_count = render_view_pair(selected, 0)
            state = selected
            message = f"Loaded {scene}." if style else f"Loaded {scene}. Run Style to create a {mode} result."
        except Exception as exc:
            message = f"Could not load the scene: {exc}"
    elif load:
        message = "\n".join(assets.missing)
    mask = first_frame_image(scene)[0] if mode == "local" and scene else None
    sources = ["Original", "Stylized"] if state and state["style"] else ["Original"]
    return (state, original, stylized, None, gr.update(choices=sources, value=sources[-1]),
            mask, [], [], "Click the first frame to mark the object or its background.",
            check_mask_and_scene_status(scene, mode), message,
            gr.update(value=0, maximum=max(1, view_count - 1), interactive=view_count > 1))


def load_workspace(scene, mode):
    return workspace(scene, mode, True)


def select_workspace(scene, mode, state):
    return workspace(scene, mode, bool(state and state["scene"] == scene))


@lru_cache(maxsize=1)
def render_scene(scene_name, base_ply, version):
    del version  # File revision is part of the cache key.
    model_dir = Path(base_ply).parents[2]
    cfg = model_config(model_dir)
    args = Namespace(
        source_path=source_path_for(scene_name), model_path=str(model_dir),
        sh_degree=cfg.get("sh_degree", 3), images=cfg.get("images", "images"),
        resolution=cfg.get("resolution", -1), white_background=cfg.get("white_background", False),
        depths="", data_device="cpu", train_test_exp=False, eval=True,
    )
    gaussians = GaussianModel(args.sh_degree)
    iteration = int(Path(base_ply).parent.name.split("_")[-1])
    scene = Scene(args, gaussians, load_iteration=iteration, shuffle=False)
    return scene, gaussians, args


@lru_cache(maxsize=1)
def style_gaussians(ply, degree, version):
    model = GaussianModel(degree)
    model.load_ply(ply)
    return model


def frame_image(camera, model, white_background):
    with torch.no_grad():
        background = model.get_xyz.new_full((3,), float(white_background))
        pipe = Namespace(compute_cov3D_python=False, convert_SHs_python=False, debug=False, antialiasing=False)
        return T.ToPILImage()(render(camera, model, pipe, background)["render"].clamp(0, 1).cpu())


def render_view_pair(state, index):
    scene, base, args = render_scene(state["scene"], state["base"], os.stat(state["base"]).st_mtime_ns)
    cameras = sorted(scene.getTrainCameras() + scene.getTestCameras(), key=lambda cam: cam.image_name)
    if not cameras:
        raise ValueError("No registered cameras for this scene.")
    cam = cameras[min(max(0, int(index)), len(cameras) - 1)]
    original = frame_image(cam, base, args.white_background)
    styled = None
    if state["style"]:
        ply = state["style"]
        model = style_gaussians(ply, args.sh_degree, os.stat(ply).st_mtime_ns)
        styled = frame_image(cam, model, args.white_background)
    return original, styled, len(cameras)


def camera_views(state, index):
    if not state:
        return None, None
    try:
        original, styled, _ = render_view_pair(state, index)
        return original, styled
    except Exception as exc:
        raise gr.Error(f"Camera preview failed: {exc}") from exc


def add_mask_click(scene_name, click_mode, points, labels, evt: gr.SelectData):
    points = list(points or [])
    labels = list(labels or [])
    image, image_path = first_frame_image(scene_name)
    if not image_path:
        return points, labels, image, "No first frame found for this scene."

    x, y = evt.index
    label = 1 if "Foreground" in click_mode else 0
    points.append([int(x), int(y)])
    labels.append(label)
    preview = draw_points_and_mask(image, points, labels)
    return points, labels, preview, f"Points: {len(points)} | last=({int(x)}, {int(y)}) | label={label}"


def reset_mask_points(scene_name):
    image, image_path = first_frame_image(scene_name)
    return [], [], image, f"Reset points. First frame: {rel_to_project(image_path)}"


def generate_sam2_masks_from_points(scene_name, points, labels, progress=gr.Progress()):
    points = points or []
    labels = labels or []
    if not points:
        image, _ = first_frame_image(scene_name)
        return image, "Add at least one foreground/background click before generating masks.", check_mask_and_scene_status(scene_name, "local")
    if not os.path.isfile(SAM2_CHECKPOINT):
        image, _ = first_frame_image(scene_name)
        return image, f"SAM2 checkpoint not found: {rel_to_project(SAM2_CHECKPOINT)}", check_mask_and_scene_status(scene_name, "local")

    source_path = source_path_for(scene_name)
    image_dir = os.path.join(source_path, "images")
    image_names = list_scene_images(scene_name)
    if not image_names:
        return make_placeholder_image(), "No images found for mask generation.", check_mask_and_scene_status(scene_name, "local")

    model_dir = style_model_path_for(scene_name, "local")
    mask_dir = mask_dir_for(scene_name)
    os.makedirs(mask_dir, exist_ok=True)
    temp_video_dir = os.path.join(image_dir, "_tmp_sam2_video_gradio")
    shutil.rmtree(temp_video_dir, ignore_errors=True)
    os.makedirs(temp_video_dir, exist_ok=True)

    try:
        from sam2.build_sam import build_sam2_video_predictor

        name_mapping = {}
        for idx, name in enumerate(image_names):
            seq_name = f"{idx:05d}.jpg"
            name_mapping[seq_name] = name
            shutil.copy2(os.path.join(image_dir, name), os.path.join(temp_video_dir, seq_name))

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        predictor = build_sam2_video_predictor(SAM2_CONFIG, SAM2_CHECKPOINT, device=device)
        inference_state = predictor.init_state(video_path=temp_video_dir)
        predictor.add_new_points_or_box(
            inference_state,
            frame_idx=0,
            obj_id=1,
            points=np.array(points, dtype=np.float32),
            labels=np.array(labels, dtype=np.int32),
        )

        first_mask = None
        saved_count = 0
        for out_frame_idx, _, out_mask_logits in progress.tqdm(
            predictor.propagate_in_video(inference_state),
            desc="Propagating SAM2 masks",
        ):
            mask_np = (out_mask_logits[0, 0] > 0.0).cpu().numpy().astype(np.uint8)
            orig_name = name_mapping[f"{out_frame_idx:05d}.jpg"]
            Image.fromarray(mask_np * 255).save(os.path.join(mask_dir, f"mask_{orig_name}"))
            saved_count += 1
            if out_frame_idx == 0:
                first_mask = mask_np

        first_img, _ = first_frame_image(scene_name)
        preview = draw_points_and_mask(first_img, points, labels, first_mask)
        status = (
            f"Generated {saved_count}/{len(image_names)} SAM2 masks.\n"
            f"Mask dir: {rel_to_project(mask_dir)}\n"
            f"Local style output dir: {rel_to_project(model_dir)}"
        )
        return preview, status, check_mask_and_scene_status(scene_name, "local")
    except Exception as exc:
        first_img, _ = first_frame_image(scene_name)
        return draw_points_and_mask(first_img, points, labels), f"SAM2 mask generation failed: {exc}", check_mask_and_scene_status(scene_name, "local")
    finally:
        shutil.rmtree(temp_video_dir, ignore_errors=True)


def build_style_command(scene_name, style_image_path, mode, use_warmup, color_weight, semantic_weight):
    assets = resolve_base_assets(scene_name)
    model_dir = style_model_path_for(scene_name, mode)
    os.makedirs(model_dir, exist_ok=True)
    color_warmup_iters = 100 if use_warmup else 0

    command = [
        sys.executable,
        "demo.py",
        "-m",
        model_dir,
        "--point_cloud",
        assets.point_cloud_path,
        "--style",
        style_image_path,
        "--source_path",
        assets.source_path,
        "--mode",
        mode,
        "--nnfm_mode",
        "cas",
        "--color_weight",
        str(float(color_weight)),
        "--semantic_weight",
        str(float(semantic_weight)),
        "--color_warmup_iterations",
        str(color_warmup_iters),
        "--save_iterations",
        str(STYLE_ITERATION),
    ]
    return command, model_dir, assets


def execute_style_transfer(state, scene_name, style_image_path, mode, use_warmup, color_weight, semantic_weight):
    def status(message):
        return message, gr.skip(), gr.skip(), gr.skip()

    if not state or state["scene"] != scene_name or state["mode"] != mode:
        yield status("Load the selected scene before running style transfer.")
        return
    style_image_path = file_value_to_path(style_image_path)
    if not style_image_path:
        yield status("Select or upload a style image first.")
        return
    if mode == "local":
        ready, mask_count, image_count = mask_cache_ready(scene_name)
        if not ready:
            yield status(f"Local masks ready: {mask_count}/{image_count}. Generate masks in the Local Mask panel first.")
            return

    command, model_dir, _ = build_style_command(scene_name, style_image_path, mode, use_warmup, color_weight, semantic_weight)
    render_scene.cache_clear()
    style_gaussians.cache_clear()
    torch.cuda.empty_cache()
    tail = deque([f"Styling {scene_name} · {mode}"], maxlen=40)
    yield status(tail[0])
    try:
        with subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                tail.append(line.rstrip())
                yield status("\n".join(tail))
            if process.wait():
                raise RuntimeError(f"demo.py exited with code {process.returncode}")
        ply, _ = find_scene_point_cloud(model_dir, STYLE_ITERATION)
        if not ply:
            raise FileNotFoundError(f"No stylized point cloud under {model_dir}")
        tail.append(f"Style transfer complete. Loaded {rel_to_project(ply)}")
        yield ("\n".join(tail), dict(state, style=ply), None,
               gr.update(choices=["Original", "Stylized"], value="Stylized"))
    except Exception as exc:
        yield status("\n".join([*tail, f"Style transfer failed: {exc}"]))


def execute_pipeline_rendering(state, source, track, progress=gr.Progress()):
    if not state:
        raise gr.Error("Load a scene before rendering a video.")
    if source not in ("Original", "Stylized") or track not in ("Train", "Test"):
        raise gr.Error("Select a model and a camera trajectory.")
    ply = state["style"] if source == "Stylized" else state["base"]
    if not ply:
        raise gr.Error("Run Style before rendering a stylized video.")
    encoder = shutil.which("ffmpeg")
    if not encoder:
        raise gr.Error("Install FFmpeg with the libx264 encoder to render MP4 videos.")
    yield None, f"Rendering {source.lower()} scene along the {track.lower()} trajectory…"
    output = None
    try:
        scene, model, args = render_scene(state["scene"], state["base"], os.stat(state["base"]).st_mtime_ns)
        cameras = scene.getTrainCameras() if track == "Train" else scene.getTestCameras()
        if not cameras:
            raise ValueError(f"The evaluation split has no {track.lower()} cameras.")
        if source == "Stylized":
            model = style_gaussians(ply, args.sh_degree, os.stat(ply).st_mtime_ns)
        target = Path(ply).parents[2] / "gradio_sequence"
        target.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"{source.lower()}_{track.lower()}_", dir=target))
        video = output / f"{source.lower()}-{track.lower()}.mp4"
        frame_count = render_camera_video(cameras, lambda cam: frame_image(cam, model, args.white_background),
                                         video, encoder, progress)
    except Exception as exc:
        if output is not None:
            shutil.rmtree(output, ignore_errors=True)
        reason = getattr(exc, "stderr", None) or str(exc)
        raise gr.Error(f"Video rendering failed: {reason}") from exc
    yield str(video), (f"{source} · {track} · {len(cameras)} camera views · "
                       f"{frame_count} frames at {VIDEO_FPS} fps\n{rel_to_project(video)}")


theme = gr.themes.Base(
    primary_hue="blue", neutral_hue="slate", font=["Inter", "Segoe UI", "sans-serif"],
)

with gr.Blocks(
    title="DCGS Studio · 3D Scene Stylization",
    theme=theme,
    css=Path(PROJECT_ROOT, "assets", "studio.css").read_text(encoding="utf-8"),
) as demo:
    loaded = gr.State(None)
    mask_points_state = gr.State([])
    mask_labels_state = gr.State([])

    gr.HTML(
        '<header class="studio-brand"><span class="studio-mark" aria-hidden="true"></span>'
        '<strong>DCGS</strong><span class="brand-divider" aria-hidden="true"></span>Studio</header>',
        padding=False,
    )
    with gr.Row(elem_id="studio-heading"):
        gr.Markdown("# 3D scene stylization")
        style_mode = gr.Radio(
            choices=[("Global", "global"), ("Local", "local")], value="global",
            label="Stylization mode", show_label=False, container=False,
            elem_id="mode-picker", elem_classes="segmented",
        )

    with gr.Row(elem_id="studio-settings"):
        with gr.Column(min_width=0, elem_classes="settings-group"):
            gr.Markdown("### Scene")
            input_scene_name = gr.Dropdown(
                choices=SCENE_CHOICES, value=DEFAULT_SCENE, label="Dataset scene",
                show_label=False, interactive=True, container=False,
            )
            load_scene_btn = gr.Button("Load Scene & Initialize", elem_classes="quiet-button")
        with gr.Column(min_width=0, elem_classes="settings-group"):
            gr.Markdown("### Style image")
            style_image_preview = gr.Image(
                label="Style image", show_label=False, height=108, type="filepath",
                interactive=True, placeholder="Drop or upload an image", elem_id="style-input",
            )
        with gr.Column(min_width=0, elem_classes="settings-group"):
            with gr.Row(elem_classes="card-heading"):
                gr.Markdown("### Optimization")
                enable_warmup = gr.Checkbox(label="Color warm-up", value=True, container=False)
            color_weight = gr.Slider(
                0.0, 1.0, value=0.25, step=0.05, label="Color weight", container=False,
            )
            semantic_weight = gr.Slider(
                0.0, 5.0, value=1.0, step=0.1, label="Semantic weight", container=False,
            )

    gr.Markdown("## Scene comparison", elem_id="comparison-heading")
    with gr.Row(elem_id="media-grid", equal_height=True):
        with gr.Column(min_width=0, elem_classes="media-card"):
            gr.Markdown("### Original scene")
            original_image = gr.Image(label="Original camera view", show_label=False, interactive=False,
                                      format="png", height=285, elem_classes="compare-view")
            camera_slider = gr.Slider(0, 1, value=0, step=1, label="Shared camera view", interactive=False)
        with gr.Column(min_width=0, elem_classes="media-card"):
            gr.Markdown("### Stylized scene")
            styled_image = gr.Image(label="Stylized camera view", show_label=False, interactive=False,
                                    format="png", height=285, elem_classes="compare-view")
            with gr.Row(elem_classes="card-actions"):
                style_btn = gr.Button("Run Style", variant="primary", elem_classes="primary-action")
        with gr.Column(min_width=0, elem_classes="media-card"):
            gr.Markdown("### Trajectory video")
            video_output = gr.Video(label="Trajectory video", show_label=False, interactive=False,
                                    height=285, elem_classes="compare-view")
            with gr.Row(elem_id="video-options"):
                video_source = gr.Dropdown(["Original"], value="Original", label="Model", interactive=True, min_width=80)
                track = gr.Radio(["Train", "Test"], value="Train", label="Trajectory", elem_classes="segmented")
            with gr.Row(elem_classes="card-actions"):
                render_btn = gr.Button("Render video", elem_classes="secondary-action")

    with gr.Column(visible=False, elem_id="mask-panel", elem_classes="media-card") as mask_panel:
        with gr.Row(elem_classes="card-heading"):
            gr.Markdown("### Local Mask")
            mask_click_mode = gr.Radio(
                ["Foreground", "Background"], value="Foreground", label="Click label",
                show_label=False, container=False, elem_classes="segmented",
            )
        local_mask_image = gr.Image(label="Select points on the first frame", interactive=False, type="pil",
                                    show_label=False, height=320)
        mask_status_box = gr.Textbox(label="Mask status", show_label=False, interactive=False, lines=1,
                                     max_lines=3, container=False, elem_classes="mask-feedback")
        with gr.Row(elem_classes="card-actions"):
            reset_mask_btn = gr.Button("Reset Points", elem_classes="quiet-button")
            generate_mask_btn = gr.Button("Generate / Propagate Mask", elem_classes="secondary-action")

    with gr.Accordion("Activity & scene details", open=False, elem_id="activity-panel"):
        with gr.Row():
            interaction_log = gr.Textbox(
                label="Run log", interactive=False, value="Waiting for scene load.",
                lines=3, max_lines=10, elem_classes="studio-log",
            )
            resolved_status_box = gr.Textbox(
                label="Scene details", value=check_mask_and_scene_status(DEFAULT_SCENE, "global"),
                interactive=False, lines=3, max_lines=8, elem_classes="studio-log",
            )

    workspace_outputs = [
        loaded, original_image, styled_image, video_output, video_source,
        local_mask_image, mask_points_state, mask_labels_state, mask_status_box, resolved_status_box,
        interaction_log, camera_slider,
    ]
    camera_inputs = [loaded, camera_slider]
    camera_outputs = [original_image, styled_image]
    jobs = dict(concurrency_id="studio-models", concurrency_limit=1)
    style_mode.change(lambda mode: gr.update(visible=mode == "local"), style_mode, mask_panel, queue=False)
    gr.on([input_scene_name.change, style_mode.change], select_workspace,
          [input_scene_name, style_mode, loaded], workspace_outputs, **jobs)
    load_scene_btn.click(load_workspace, [input_scene_name, style_mode], workspace_outputs, **jobs)
    camera_slider.input(camera_views, camera_inputs, camera_outputs, trigger_mode="always_last",
                        show_progress="hidden", **jobs)

    local_mask_image.select(
        fn=add_mask_click,
        inputs=[input_scene_name, mask_click_mode, mask_points_state, mask_labels_state],
        outputs=[mask_points_state, mask_labels_state, local_mask_image, mask_status_box],
    )
    reset_mask_btn.click(
        fn=reset_mask_points,
        inputs=[input_scene_name],
        outputs=[mask_points_state, mask_labels_state, local_mask_image, mask_status_box],
    )
    generate_mask_btn.click(
        fn=generate_sam2_masks_from_points,
        inputs=[input_scene_name, mask_points_state, mask_labels_state],
        outputs=[local_mask_image, mask_status_box, resolved_status_box],
        **jobs,
    )

    style_job = style_btn.click(
        execute_style_transfer, [loaded, input_scene_name, style_image_preview, style_mode,
                                 enable_warmup, color_weight, semantic_weight],
        [interaction_log, loaded, video_output, video_source], **jobs,
    )
    style_job.then(camera_views, camera_inputs, camera_outputs, **jobs)
    gr.on([track.input, video_source.input], lambda: None, outputs=video_output, **jobs)
    render_btn.click(execute_pipeline_rendering, [loaded, video_source, track], [video_output, interaction_log], **jobs)


if __name__ == "__main__":
    demo.launch()
