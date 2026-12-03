# DCGS: Diffusion-Prior-Guided Controllable Style Transfer for 3D Gaussian Splatting

This is the official PyTorch implementation of DCGS. If you find this project useful, please consider giving it a star ⭐ on GitHub.

> **DCGS: Diffusion-Prior-Guided Controllable Style Transfer for 3D Gaussian Splatting** <br>
> [Boyu He](https://iiiiiiiword.github.io), [Yunfan Ye](https://yunfan1202.github.io/), Xichen Tan, Zhiping Cai <br>
> *AAAI 2027* <br>
> [Project Page]() | [Paper]()

## 📖 Introduction
**TL;DR: DCGS transfers the style of a reference image to an entire 3D Gaussian scene or to an object selected with a few clicks in one view.**
<div align="center">
  <img src="assets/teaser.png" width="800" alt="DCGS paper teaser">
</div>

<p align="justify">
<strong>Abstract:</strong> Transferring an artistic style to a 3D scene requires matching reference textures to suitable scene regions and keeping edits consistent across viewpoints. DCGS uses diffusion features to guide both whole-scene and object-level style transfer. It first prunes unusually broad, low-opacity Gaussians that can become visible as artifacts after editing. For a local edit, DCGS propagates the user's selection across views with SAM 2 and uses depth-aware voting to identify the corresponding 3D Gaussians. A color warm-up transfers the reference palette. Context-Aware Sparse Nearest Neighbor Feature Matching (CAS-NNFM) then uses diffusion features and color cues to choose texture matches. Across the scenes evaluated in the paper, this approach reduces misplaced textures and style leakage at object boundaries.
</p>

## 🏁 Setup

The project uses the following environment. The paper experiments ran on an NVIDIA GeForce RTX 4090.

- Ubuntu 22.04
- Python 3.10
- PyTorch 2.5.1 and torchvision 0.20.1 (CUDA 12.4)

### Create a Conda Environment

```bash
conda create -n DCGS python=3.10 -y
conda activate DCGS
```

Install the CUDA 12.4 build of PyTorch and torchvision, then run the following commands from the DCGS repository root. The native extensions require a compatible CUDA toolkit with `nvcc` and a C++ compiler.

```bash
python -m pip install diffusers==0.30.3 transformers==4.40.0 huggingface-hub==0.36.2 \
  numpy pillow plyfile tqdm matplotlib opencv-python scikit-image imageio ninja setuptools wheel
```

Copy `submodules/diff-gaussian-rasterization` and `submodules/simple-knn` from a recursive checkout of the [3DGS repository](https://github.com/graphdeco-inria/gaussian-splatting) into this project's `submodules/` directory. Upstream revision `54c035f` provides the rasterizer with depth output used by DCGS.

```bash
python -m pip install --no-build-isolation ./submodules/diff-gaussian-rasterization ./submodules/simple-knn
```

### Download pretrained models

- **[Stable Diffusion v1.5](https://ai.gitee.com/hf-models/runwayml/stable-diffusion-v1-5/tree/main)** provides the diffusion features for both global and local editing. Place its Diffusers-format checkpoint in `pre_models/stable-diffusion-v1-5/`, or pass another directory with `--pretrained_model_path`.
- **VGG-16** provides the style features. 
- **[SAM 2](https://github.com/facebookresearch/sam2)** propagates object selections for local editing. Install the SAM 2 package and place `sam2.1_hiera_small.pt` in `pre_models/sam2/checkpoints/`. 

## 🚀 Inference

The example below uses the [LLFF dataset](https://nerfbaselines.github.io/llff). Set `STYLE` to your reference image. 

```bash
SCENE=datasets/llff/flower
RUN=output/llff/flower
STYLE=datasets/styles/0.jpg
BASE="$RUN/stage1/point_cloud/iteration_30000/point_cloud.ply"
```

**Reconstruct the scene once.** If you already have a trained 3DGS point cloud for this scene, set `BASE` to its PLY file and continue to stylization.

```bash
python train.py -s "$SCENE" -m "$RUN/stage1" --disable_viewer
```

**Choose a global or local edit.** Both modes use 100 color warm-up steps followed by 700 style optimization steps.

```bash
# Transfer the reference style to the entire scene
python demo.py -s "$SCENE" -m "$RUN/global" --point_cloud "$BASE" --style "$STYLE" --mode global

# Transfer the reference style to a selected object
python demo.py -s "$SCENE" -m "$RUN/local" --point_cloud "$BASE" --style "$STYLE" --mode local
```

For a local edit, left-click the object and right-click any regions to exclude in the first image, then close the window. DCGS saves the propagated masks in the run's `tracked_2d_masks/` folder. Use a new output directory when selecting a different object.

**Render the result.** Choose the run you want to render. The first command below saves training-view images and the second renders a camera-path video. For a spiral video of Flower, keep `poses_bounds.npy` in the scene directory.

```bash
EDIT="$RUN/local"  # or "$RUN/global"
python render.py -m "$EDIT" --iteration 30800 --skip_test
python render.py -m "$EDIT" --iteration 30800 --video --fps 30
```

## ⚙️ Gradio interface

```bash
python -m pip install 'gradio>=5,<6'
python gradio_demo.py
```

Open the local address printed in the terminal. Select a scene and click **Load Scene & Initialize**. The **Shared camera view** slider shows the original and saved stylized renders side by side from the same camera. To create a new result, upload a style image and click **Run Style**. For local editing, first mark the target in **Local Mask** and click **Generate / Propagate Mask**.

In **Trajectory video**, choose **Original** or **Stylized** and the **Train** or **Test** split, then click **Render video**. The studio renders intermediate camera poses between the selected views and exports a 30 fps MP4.

## 🔗 Related projects

We thank the authors of the following projects for making their work available.

- [3D Gaussian Splatting]() for Gaussian scene reconstruction and rendering.
- [StylizedGS]() for its work on controllable Gaussian stylization.
- [Diffusers]() for the Stable Diffusion implementation.
- [SAM 2]() for promptable segmentation and mask propagation.

Questions and feedback are welcome. [Open an issue]()
