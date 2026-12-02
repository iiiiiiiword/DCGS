import os
import shutil
import subprocess
import sys
import time
from argparse import Namespace

import gradio as gr
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw

from gaussian_renderer import render
from scene import GaussianModel, Scene


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS_ROOT = os.path.join(PROJECT_ROOT, "datasets")
OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "output")
BASE_MODEL_DIR = "stage1"
BASE_ITERATION = 30000
STYLE_ITERATION = 30800
VALID_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
SAM2_CHECKPOINT = os.path.join(PROJECT_ROOT, "pre_models/sam2/checkpoints/sam2.1_hiera_small.pt")
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"

GLOBAL_GAUSSIANS = None
GLOBAL_SCENE = None
GLOBAL_CAMERAS = []
ACTIVE_SCENE = ""
ACTIVE_MODEL_PATH = ""
ACTIVE_POINT_CLOUD_PATH = ""
ACTIVE_ITERATION = None
IS_STYLIZED = False
STYLE_TRANSFER_RUNNING = False

CSS_STYLE = """
body, .gradio-container { background-color: #1c1d22 !important; color: #e3e4e8 !important; }
.sidebar-panel { background-color: #24252a !important; border-left: 1px solid #2f313a !important; padding: 12px !important; }
.section-title { font-size: 13px; font-weight: bold; color: #b0b3b8; margin-top: 12px; margin-bottom: 6px; border-bottom: 1px solid #2f313a; padding-bottom: 3px; }
button { border: 1px solid #434651 !important; font-size: 13px !important; font-weight: bold !important; }
input, select, textarea { background-color: #2b2c33 !important; color: white !important; border: 1px solid #434651 !important; }
.gradio-container [role="tablist"] button,
.gradio-container [role="tablist"] button span,
.gradio-container .tab-nav button,
.gradio-container .tab-nav button span {
    color: #ffffff !important;
    opacity: 1 !important;
}
.gradio-container [role="tablist"] button[aria-selected="true"],
.gradio-container .tab-nav button.selected {
    color: #ffffff !important;
    border-bottom-color: #ff7a2f !important;
}
"""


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
    return has_images and (has_colmap or has_blender)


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
    (scene for scene in ("llff/horns", "tandt/m60", "in2n/face") if scene in SCENE_CHOICES),
    SCENE_CHOICES[0] if SCENE_CHOICES else "",
)


def source_path_for(scene_name):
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


def build_dataset_args(source_path, model_path):
    return Namespace(
        sh_degree=3,
        source_path=source_path,
        model_path=model_path,
        images="images",
        depths="",
        resolution=-1,
        white_background=False,
        data_device="cuda",
        eval=False,
        train_test_exp=False,
    )


def load_scene_model(scene_name, model_path, iteration, point_cloud_path=None):
    global GLOBAL_GAUSSIANS, GLOBAL_SCENE, GLOBAL_CAMERAS
    global ACTIVE_SCENE, ACTIVE_MODEL_PATH, ACTIVE_POINT_CLOUD_PATH, ACTIVE_ITERATION
    dataset_args = build_dataset_args(source_path_for(scene_name), model_path)
    GLOBAL_GAUSSIANS = GaussianModel(dataset_args.sh_degree)
    GLOBAL_SCENE = Scene(dataset_args, GLOBAL_GAUSSIANS, load_iteration=iteration, shuffle=False)
    GLOBAL_CAMERAS = GLOBAL_SCENE.getTrainCameras().copy()
    ACTIVE_SCENE = scene_name
    ACTIVE_MODEL_PATH = model_path
    ACTIVE_ITERATION = iteration
    if point_cloud_path:
        ACTIVE_POINT_CLOUD_PATH = point_cloud_path
    elif iteration is not None:
        ACTIVE_POINT_CLOUD_PATH = os.path.join(model_path, "point_cloud", f"iteration_{iteration}", "point_cloud.ply")
    else:
        ACTIVE_POINT_CLOUD_PATH = ""


def gaussian_state_error():
    if GLOBAL_GAUSSIANS is None:
        return "Gaussian model is not loaded."

    checks = (
        ("xyz", getattr(GLOBAL_GAUSSIANS, "_xyz", None), 2, 3),
        ("opacity", getattr(GLOBAL_GAUSSIANS, "_opacity", None), 2, 1),
        ("scaling", getattr(GLOBAL_GAUSSIANS, "_scaling", None), 2, 3),
        ("rotation", getattr(GLOBAL_GAUSSIANS, "_rotation", None), 2, 4),
    )
    for name, tensor, ndim, width in checks:
        if tensor is None:
            return f"Gaussian tensor '{name}' is missing."
        if tensor.ndim != ndim:
            return f"Gaussian tensor '{name}' has shape {tuple(tensor.shape)}, expected {ndim}D."
        if tensor.shape[-1] != width:
            return f"Gaussian tensor '{name}' has shape {tuple(tensor.shape)}, expected last dim {width}."
    return ""


def reload_active_scene(scene_name, allow_base_fallback=True):
    global IS_STYLIZED
    model_path = ACTIVE_MODEL_PATH or base_model_path_for(scene_name)
    preferred = STYLE_ITERATION if model_path != base_model_path_for(scene_name) else BASE_ITERATION
    ply_path, iteration = find_scene_point_cloud(model_path, preferred_iteration=preferred)
    if not ply_path and allow_base_fallback:
        model_path = base_model_path_for(scene_name)
        ply_path, iteration = find_scene_point_cloud(model_path, preferred_iteration=BASE_ITERATION)
    if not ply_path:
        return f"Cannot recover renderer: no point cloud found for active model {rel_to_project(model_path)}."

    load_scene_model(scene_name, model_path, iteration, ply_path)
    IS_STYLIZED = model_path != base_model_path_for(scene_name)
    return ""


def camera_slider_update():
    max_idx = max(0, len(GLOBAL_CAMERAS) - 1)
    return gr.update(minimum=0, maximum=max_idx, value=0)


def render_single_frame(camera_idx):
    if GLOBAL_GAUSSIANS is None or not GLOBAL_CAMERAS:
        return make_placeholder_image(), "Scene is not loaded."

    state_error = gaussian_state_error()
    if state_error:
        return make_placeholder_image(), f"Renderer state is invalid: {state_error}"

    idx = max(0, min(int(camera_idx), len(GLOBAL_CAMERAS) - 1))
    view_cam = GLOBAL_CAMERAS[idx]
    background = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    pipe_args = Namespace(compute_cov3D_python=False, convert_SHs_python=False, debug=False, antialiasing=False)

    try:
        with torch.no_grad():
            render_pkg = render(view_cam, GLOBAL_GAUSSIANS, pipe_args, background)
            image_tensor = torch.clamp(render_pkg["render"], min=0.0, max=1.0)
            pil_img = T.ToPILImage()(image_tensor.cpu())
    except Exception as exc:
        return make_placeholder_image(), f"Single-frame render failed: {exc}"

    state = "stylized" if IS_STYLIZED else "base"
    return pil_img, (
        f"Viewer: {state} scene | camera {idx}/{len(GLOBAL_CAMERAS) - 1} | uid={view_cam.uid}\n"
        f"Model: {rel_to_project(ACTIVE_MODEL_PATH)}\n"
        f"Point cloud: {rel_to_project(ACTIVE_POINT_CLOUD_PATH)}"
    )


def load_base_3dgs_scene(scene_name):
    global IS_STYLIZED
    assets = resolve_base_assets(scene_name)
    if assets.missing:
        placeholder = make_placeholder_image()
        return "\n".join(assets.missing), placeholder, placeholder, camera_slider_update(), [], [], check_mask_and_scene_status(scene_name, "local")

    try:
        IS_STYLIZED = False
        load_scene_model(assets.scene_name, assets.model_path, assets.iteration, assets.point_cloud_path)
        init_img, render_status = render_single_frame(0)
        first_img, first_path = first_frame_image(assets.scene_name)
        status = (
            f"Loaded base scene: {assets.scene_name}\n"
            f"Dataset: {rel_to_project(assets.source_path)}\n"
            f"Point cloud: {rel_to_project(assets.point_cloud_path)}\n"
            f"Cameras: {len(GLOBAL_CAMERAS)}\n"
            f"Mask first frame: {rel_to_project(first_path)}\n"
            f"{render_status}"
        )
        return status, init_img, first_img, camera_slider_update(), [], [], check_mask_and_scene_status(assets.scene_name, "local")
    except Exception as exc:
        placeholder = make_placeholder_image()
        return f"Scene load failed: {exc}", placeholder, placeholder, camera_slider_update(), [], [], check_mask_and_scene_status(scene_name, "local")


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


def execute_style_transfer(scene_name, style_image_path, mode, use_warmup, color_weight, semantic_weight):
    global IS_STYLIZED, STYLE_TRANSFER_RUNNING
    style_image_path = file_value_to_path(style_image_path)
    if GLOBAL_SCENE is None:
        yield "Load a scene before running style transfer.", gr.update(), gr.update()
        return
    if not style_image_path:
        yield "Select or upload a style image first.", gr.update(), gr.update()
        return

    assets = resolve_base_assets(scene_name)
    if assets.missing:
        yield "Cannot run style transfer:\n" + "\n".join(assets.missing), gr.update(), gr.update()
        return

    if mode == "local":
        ready, mask_count, image_count = mask_cache_ready(scene_name)
        if not ready:
            yield (
                f"Local style needs SAM2 masks first: {mask_count}/{image_count} found.\n"
                "Open the Local Mask tab, click foreground/background points, then run Generate / Propagate Mask."
            ), gr.update(), gr.update()
            return

    command, model_dir, _ = build_style_command(scene_name, style_image_path, mode, use_warmup, color_weight, semantic_weight)
    header = [
        "Starting real style transfer via demo.py",
        f"Scene: {scene_name}",
        f"Mode: {mode}",
        f"Output: {rel_to_project(model_dir)}",
        f"Style: {rel_to_project(style_image_path)}",
        "Command: " + " ".join(rel_to_project(item) if item.startswith(PROJECT_ROOT) else item for item in command),
        "",
    ]
    STYLE_TRANSFER_RUNNING = True
    yield "\n".join(header), gr.update(), gr.update()

    try:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except Exception as exc:
        STYLE_TRANSFER_RUNNING = False
        yield "\n".join(header + [f"Failed to start style transfer: {exc}"]), gr.update(), gr.update()
        return

    tail = []
    for line in process.stdout:
        tail.append(line.rstrip())
        tail = tail[-40:]
        yield "\n".join(header + tail), gr.update(), gr.update()

    return_code = process.wait()
    if return_code != 0:
        STYLE_TRANSFER_RUNNING = False
        yield "\n".join(header + tail + [f"Style transfer failed with exit code {return_code}."]), gr.update(), gr.update()
        return

    stylized_ply, stylized_iter = find_scene_point_cloud(model_dir, preferred_iteration=STYLE_ITERATION)
    if not stylized_ply:
        STYLE_TRANSFER_RUNNING = False
        yield "\n".join(header + tail + [f"Training finished, but no stylized point cloud was found in {rel_to_project(model_dir)}."]), gr.update(), gr.update()
        return

    try:
        load_scene_model(scene_name, model_dir, stylized_iter, stylized_ply)
        IS_STYLIZED = True
        image, render_status = render_single_frame(0)
        done_log = "\n".join(
            header
            + tail[-20:]
            + [
                "",
                "Style transfer complete.",
                f"Loaded stylized point cloud: {rel_to_project(stylized_ply)}",
                render_status,
            ]
        )
        STYLE_TRANSFER_RUNNING = False
        yield done_log, image, camera_slider_update()
    except Exception as exc:
        STYLE_TRANSFER_RUNNING = False
        yield "\n".join(header + tail + [f"Stylized model reload failed: {exc}"]), gr.update(), gr.update()


def execute_pipeline_rendering(scene_name, progress=gr.Progress()):
    if STYLE_TRANSFER_RUNNING:
        yield gr.update(), "Style transfer is still running. Wait until the stylized point cloud is loaded before rendering a sequence."
        return
    if GLOBAL_SCENE is None or GLOBAL_GAUSSIANS is None:
        yield make_placeholder_image(), "Load a scene before rendering."
        return
    if ACTIVE_SCENE and ACTIVE_SCENE != scene_name:
        yield gr.update(), (
            f"Selected scene is {scene_name}, but the loaded renderer is {ACTIVE_SCENE}.\n"
            "Load the selected scene before rendering a sequence."
        )
        return

    state_error = gaussian_state_error()
    if state_error:
        recover_error = reload_active_scene(scene_name, allow_base_fallback=False)
        if recover_error:
            yield gr.update(), f"Renderer state was invalid: {state_error}\n{recover_error}"
            return
        state_error = gaussian_state_error()
        if state_error:
            yield gr.update(), f"Renderer state is still invalid after reload: {state_error}"
            return

    scene = GLOBAL_SCENE
    gaussians = GLOBAL_GAUSSIANS
    active_model_path = ACTIVE_MODEL_PATH
    active_point_cloud_path = ACTIVE_POINT_CLOUD_PATH
    active_iteration = ACTIVE_ITERATION
    active_is_stylized = IS_STYLIZED

    if active_is_stylized and active_model_path == base_model_path_for(scene_name):
        yield gr.update(), "Renderer state says stylized, but the active model path is the base model. Reload the stylized result first."
        return
    if not active_point_cloud_path or not os.path.isfile(active_point_cloud_path):
        yield gr.update(), f"Active point cloud is missing: {rel_to_project(active_point_cloud_path)}"
        return

    camera_track = "train views"
    cameras = scene.getTrainCameras().copy()
    if not cameras:
        yield gr.update(), f"No cameras found for track: {camera_track}"
        return

    stamp = time.strftime("%Y%m%d_%H%M%S")
    state = "stylized" if active_is_stylized else "base"
    iteration_label = active_iteration if active_iteration is not None else "unknown"
    save_dir = os.path.join(active_model_path, "gradio_sequence", f"ours_{iteration_label}_{stamp}")
    os.makedirs(save_dir, exist_ok=True)

    background = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    pipe_args = Namespace(compute_cov3D_python=False, convert_SHs_python=False, debug=False, antialiasing=False)

    yield gr.update(), (
        f"Rendering {state} sequence from locked renderer snapshot.\n"
        f"Model: {rel_to_project(active_model_path)}\n"
        f"Point cloud: {rel_to_project(active_point_cloud_path)}\n"
        f"Frames: {len(cameras)} | Output: {rel_to_project(save_dir)}"
    )

    last_img = None
    for idx, cam in enumerate(progress.tqdm(cameras, desc=f"Rendering {camera_track}")):
        try:
            with torch.no_grad():
                render_pkg = render(cam, gaussians, pipe_args, background)
                image_tensor = torch.clamp(render_pkg["render"], min=0.0, max=1.0)
                pil_img = T.ToPILImage()(image_tensor.cpu())
        except Exception as exc:
            yield gr.update(), (
                f"Render failed at frame {idx}: {exc}\n"
                "Stopped without falling back to the base model.\n"
                f"Active point cloud: {rel_to_project(active_point_cloud_path)}"
            )
            return
        pil_img.save(os.path.join(save_dir, f"{idx:05d}.png"))
        last_img = pil_img
        if idx == 0 or (idx + 1) % 10 == 0 or idx + 1 == len(cameras):
            yield gr.update(), (
                f"Rendering {state} sequence: {idx + 1}/{len(cameras)} | uid={cam.uid}\n"
                f"Model: {rel_to_project(active_model_path)}\n"
                f"Point cloud: {rel_to_project(active_point_cloud_path)}\n"
                f"Saved to: {rel_to_project(save_dir)}"
            )

    yield last_img or gr.update(), (
        f"Render sequence complete: {len(cameras)} frames.\n"
        f"State: {state}\n"
        f"Model: {rel_to_project(active_model_path)}\n"
        f"Point cloud: {rel_to_project(active_point_cloud_path)}\n"
        f"Saved to: {rel_to_project(save_dir)}"
    )


with gr.Blocks(title="DCGS Studio", css=CSS_STYLE) as demo:
    mask_points_state = gr.State([])
    mask_labels_state = gr.State([])

    with gr.Row():
        with gr.Column(scale=3):
            gr.Markdown("Viewport System: **Live Synchronized**")
            with gr.Tabs():
                with gr.TabItem("3D Viewer"):
                    main_render_output = gr.Image(interactive=False, show_label=False, height=520, value=make_placeholder_image())
                    camera_slider = gr.Slider(0, 1, value=0, step=1, label="Camera View ID")
                with gr.TabItem("Local Mask"):
                    local_mask_image = gr.Image(
                        label="Click foreground/background points on the first frame",
                        interactive=True,
                        type="pil",
                        height=520,
                        value=first_frame_image(DEFAULT_SCENE)[0],
                    )
                    with gr.Row():
                        mask_click_mode = gr.Radio(["Foreground", "Background"], value="Foreground", label="Click label")
                        reset_mask_btn = gr.Button("Reset Points")
                        generate_mask_btn = gr.Button("Generate / Propagate Mask", variant="primary")
                    mask_status_box = gr.Textbox(label="Mask Status", interactive=False, lines=3)

            interaction_log = gr.Textbox(label="System Running Trace Logs", interactive=False, value="Waiting for scene load.", lines=10)

        with gr.Column(scale=1, elem_classes=["sidebar-panel"]):
            gr.Markdown("<div class='section-title'>Scene Assets</div>")
            input_scene_name = gr.Dropdown(choices=SCENE_CHOICES, value=DEFAULT_SCENE, label="Dataset scene", interactive=True)
            load_scene_btn = gr.Button("Load Scene & Initialize", variant="secondary")
            resolved_status_box = gr.Textbox(value=check_mask_and_scene_status(DEFAULT_SCENE, "global"), interactive=False, show_label=False, lines=7)

            gr.Markdown("<div class='section-title'>Style</div>")
            style_image_preview = gr.Image(label="Style image", show_label=True, height=180, type="filepath")
            style_mode = gr.Radio(["global", "local"], value="global", label="Optimization mode")
            enable_warmup = gr.Checkbox(label="Warm-up", value=True)
            color_weight = gr.Slider(0.0, 1.0, value=0.25, step=0.05, label="color_weight")
            semantic_weight = gr.Slider(0.0, 5.0, value=1.0, step=0.1, label="semantic_weight")
            style_btn = gr.Button("Run Style", variant="primary")

            gr.Markdown("<div class='section-title'>Render</div>")
            render_btn = gr.Button("Render Sequence", variant="secondary")

    input_scene_name.change(fn=check_mask_and_scene_status, inputs=[input_scene_name, style_mode], outputs=[resolved_status_box])
    style_mode.change(fn=check_mask_and_scene_status, inputs=[input_scene_name, style_mode], outputs=[resolved_status_box])

    load_scene_btn.click(
        fn=load_base_3dgs_scene,
        inputs=[input_scene_name],
        outputs=[
            interaction_log,
            main_render_output,
            local_mask_image,
            camera_slider,
            mask_points_state,
            mask_labels_state,
            resolved_status_box,
        ],
    )
    camera_slider.change(fn=render_single_frame, inputs=[camera_slider], outputs=[main_render_output, interaction_log])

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
    )

    style_btn.click(
        fn=execute_style_transfer,
        inputs=[input_scene_name, style_image_preview, style_mode, enable_warmup, color_weight, semantic_weight],
        outputs=[interaction_log, main_render_output, camera_slider],
    )
    render_btn.click(
        fn=execute_pipeline_rendering,
        inputs=[input_scene_name],
        outputs=[main_render_output, interaction_log],
    )


if __name__ == "__main__":
    demo.launch()
