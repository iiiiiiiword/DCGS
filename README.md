<h1 align="center">DCGS</h1>
<p align="center"><strong>Diffusion-Prior-Guided Controllable Style Transfer for 3D Gaussian Splatting</strong></p>
<p align="center">
  <a href="#how-it-works">Method</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#stylize-a-scene">Quick start</a> ·
  <a href="#render-the-result">Rendering</a> ·
  <a href="#gradio-studio">Gradio Studio</a>
</p>

Give DCGS a reconstructed 3D scene and a reference image. Transfer the style to the whole scene, or click an object to edit it across views. The result is a stylized Gaussian point cloud that you can render from new camera positions.

<!-- Paper teaser goes here. -->

## How it works

1. **Refine the Gaussians.** Scale-Aware Geometry Refinement (SAGR) prunes Gaussians with unusually large scale relative to their opacity before stylization.
2. **Select the region.** Global mode edits the whole scene. In local mode, SAM 2 propagates first-frame clicks across views. Depth-aware voting assigns the selection to 3D Gaussians, and a background loss compares unselected pixels with the pre-stylization render.
3. **Transfer color and texture.** A 100-step warm-up updates the spherical harmonic color coefficients using coarse color targets. Over the next 700 steps, Context-Aware Sparse Nearest Neighbor Feature Matching (CAS-NNFM) uses frozen diffusion features and RGB cues to choose VGG style matches from up to 4,096 sampled anchors per selected block.

## Setup

The commands below use Linux, an NVIDIA GPU, Python 3.10 and PyTorch 2.5.1 built for CUDA 12.4. Building the two 3DGS extensions also requires a compatible CUDA toolkit with `nvcc` and a C++ compiler. Run the examples from the DCGS repository root.

```bash
git clone https://github.com/iiiiiiiword/DCGS.git
cd DCGS
conda create -n dcgs python=3.10 -y
conda activate dcgs
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install diffusers==0.30.3 transformers==4.40.0 huggingface-hub==0.36.2 \
  numpy pillow plyfile tqdm matplotlib opencv-python scikit-image imageio ninja setuptools wheel
```

Build the rasterizer and nearest-neighbor extension from the upstream 3DGS revision below. Its rasterizer provides the depth output used for local selection.

```bash
git clone https://github.com/graphdeco-inria/gaussian-splatting.git ../dcgs-3dgs-deps
git -C ../dcgs-3dgs-deps checkout 54c035f7834b564019656c3e3fcc3646292f727d
git -C ../dcgs-3dgs-deps submodule update --init --recursive \
  submodules/diff-gaussian-rasterization submodules/simple-knn
python -m pip install --no-build-isolation \
  ../dcgs-3dgs-deps/submodules/diff-gaussian-rasterization \
  ../dcgs-3dgs-deps/submodules/simple-knn
```

Download the Stable Diffusion v1.5 components used for feature extraction. To use an existing Diffusers-format checkpoint, pass its directory to `demo.py --pretrained_model_path`. Torchvision downloads the ImageNet VGG-16 weights on first use. [Stable Diffusion v1.5 weights](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)

```bash
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 \
  --local-dir pre_models/stable-diffusion-v1-5 \
  --include 'tokenizer/*' 'scheduler/*' '*/config.json' 'text_encoder/model.safetensors' \
            'unet/diffusion_pytorch_model.safetensors' 'vae/diffusion_pytorch_model.safetensors'
```

<details>
<summary><strong>Local edits · install SAM 2.1 Small</strong></summary>

Global stylization needs only the models above. For a new local selection, install SAM 2 and download its Hiera Small checkpoint. [SAM 2 installation and weights](https://github.com/facebookresearch/sam2)

```bash
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/sam2.git'
mkdir -p pre_models/sam2/checkpoints
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt \
  -o pre_models/sam2/checkpoints/sam2.1_hiera_small.pt
```

The CLI currently uses an absolute checkpoint path. Set `local_sam_pt` in `DevaTrackerMaskExtractor._ensure_predictor` to the downloaded file on your machine. [Checkpoint loader](demo.py)

</details>

## Stylize a scene

The example uses the LLFF Flower scene. Supply undistorted images in `datasets/llff/flower/images/`, a COLMAP reconstruction in `datasets/llff/flower/sparse/0/`, and a reference image of your choice. Set `STYLE` to that image. [LLFF scene data](https://github.com/Fyusion/LLFF)

```bash
SCENE=datasets/llff/flower
RUN=output/llff/flower
STYLE=datasets/styles/0.jpg
BASE="$RUN/stage1/point_cloud/iteration_30000/point_cloud.ply"
```

### Reconstruct once

```bash
python train.py -s "$SCENE" -m "$RUN/stage1" --disable_viewer
```

This saves the base 3DGS model at iteration 30,000. If you already have a trained 3DGS PLY for these cameras, set `BASE` to that file and go directly to either edit below. You can reuse the base reconstruction for multiple styles.

### Global edit

```bash
python demo.py -s "$SCENE" -m "$RUN/global" \
  --point_cloud "$BASE" --style "$STYLE" --mode global
```

### Local edit

```bash
python demo.py -s "$SCENE" -m "$RUN/local" \
  --point_cloud "$BASE" --style "$STYLE" --mode local
```

Left-click the target on the first image, right-click to exclude background regions, then close the window to propagate the selection. On a headless machine, append `--sam_points 'x,y,1;x,y,0'` with your own pixel coordinates on the first image in filename order. The coordinates refer to the original image resolution.

The run caches its masks in `tracked_2d_masks/` and reuses them on subsequent runs. Choose a fresh `-m` directory when selecting a different target. To restrict which parts of the **style reference** can supply color and texture, pass a separate binary image with `--style_mask` (white selects the region).

## Render the result

Choose the completed run and render either its training views or a camera-path video. The default stylization schedule ends at iteration 30,800.

```bash
EDIT="$RUN/local"                 # Use "$RUN/global" for the whole-scene edit
python render.py -m "$EDIT" --iteration 30800 --skip_test
python render.py -m "$EDIT" --iteration 30800 --video --fps 30
```

| Artifact | Path under the run directory |
| --- | --- |
| Stylized 3D Gaussians | `point_cloud/iteration_30800/point_cloud.ply` |
| Rendered training views | `train/ours_30800/renders/*.png` |
| Camera-path video | `video/ours_30800/<run-directory-name>.mp4` |

For LLFF scenes, keep `poses_bounds.npy` in the scene directory to render the spiral trajectory.

## Gradio Studio

```bash
python -m pip install 'gradio>=5,<6'
python gradio_demo.py
```

Open the local URL printed in the terminal. Select `llff/flower` and click **Load Scene & Initialize** to open its `stage1` reconstruction. Upload a reference and choose **global** or **local**. For a local edit, mark the object in the **Local Mask** tab and click **Generate / Propagate Mask**. Click **Run Style** to start optimization. Once it finishes, use **Camera View ID** to inspect the result across training views or **Render Sequence** to save the frames.

## Acknowledgments

DCGS builds on the 3DGS reconstruction and rendering code and draws on prior work in Gaussian scene stylization. [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) · [StylizedGS](https://github.com/Kristen-Z/StylizedGS)

We use Stable Diffusion features for matching and SAM 2 for mask propagation. [Diffusers](https://github.com/huggingface/diffusers) · [SAM 2](https://github.com/facebookresearch/sam2)
