import math
import subprocess
import tempfile

import numpy as np
from PIL import ImageOps
from scipy.spatial.transform import Rotation, Slerp

from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix


VIDEO_FPS = 30


def trajectory_views(cameras, steps):
    """Yield (camera, registered index), using None for intermediate poses."""
    poses = np.linalg.inv(np.stack([cam.world_view_transform.detach().cpu().numpy().T for cam in cameras]))
    fractions = np.arange(1, steps) / steps
    for i, (left, right) in enumerate(zip(cameras, cameras[1:])):
        yield left, i
        rotations = Rotation.from_matrix(poses[i:i + 2, :3, :3])
        orientations = Slerp([0, 1], rotations)(fractions).as_matrix()
        for t, rotation in zip(fractions, orientations):
            center = (1 - t) * poses[i, :3, 3] + t * poses[i + 1, :3, 3]
            world_to_view = np.eye(4)
            world_to_view[:3, :3] = rotation.T
            world_to_view[:3, 3] = -rotation.T @ center
            view = left.world_view_transform.new_tensor(world_to_view).T
            fov_x = (1 - t) * left.FoVx + t * right.FoVx
            fov_y = (1 - t) * left.FoVy + t * right.FoVy
            principal = (1 - t) * np.asarray(left.principal_point) + t * np.asarray(right.principal_point)
            projection = getProjectionMatrix(left.znear, left.zfar, fov_x, fov_y, principal).T.to(view)
            width = round((1 - t) * left.image_width + t * right.image_width)
            height = round((1 - t) * left.image_height + t * right.image_height)
            yield MiniCam(width, height, fov_y, fov_x, left.znear, left.zfar, view, view @ projection), None
    yield cameras[-1], len(cameras) - 1


def render_camera_video(cameras, render_frame, video, encoder, progress):
    # Allow at least three seconds of motion, even on a sparse test split.
    segments = len(cameras) - 1
    steps = max(6, math.ceil(3 * VIDEO_FPS / max(1, segments)))
    view_count = segments * steps + 1
    size = (cameras[0].image_width, cameras[0].image_height)
    filters = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    if not segments:
        filters += f",tpad=stop_mode=clone:stop={VIDEO_FPS - 1}"
    command = [
        encoder, "-nostdin", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{size[0]}x{size[1]}", "-framerate", str(VIDEO_FPS), "-i", "pipe:0",
        "-vf", filters, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(video),
    ]
    with tempfile.TemporaryFile() as errors, subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as process:
        try:
            with process.stdin:
                views = trajectory_views(cameras, steps)
                for cam, index in progress.tqdm(views, total=view_count, desc="Rendering trajectory", unit="frames"):
                    image = render_frame(cam).convert("RGB")
                    if image.size != size:
                        image = ImageOps.pad(image, size)
                    if index is not None:
                        image.save(video.parent / f"{index:05d}.png")
                    process.stdin.write(image.tobytes())
        except BrokenPipeError:
            process.wait()
            errors.seek(0)
            raise RuntimeError(errors.read().decode(errors="replace") or "FFmpeg closed the video stream.") from None
        if process.wait():
            errors.seek(0)
            raise RuntimeError(errors.read().decode(errors="replace") or "FFmpeg failed to encode the video.")
    return view_count if segments else VIDEO_FPS
