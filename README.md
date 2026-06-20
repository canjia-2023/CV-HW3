# CV HW3: 2DGS + AIGC and LeRobot ACT

This repository contains the code and configurations for the Computer Vision final project. The project includes two parts: multi-source 3D asset generation and scene composition based on 2D Gaussian Splatting, and cross-environment policy learning based on LeRobot ACT.

## Repository Structure

```text
.
+-- configs/
|   `-- dreamfusion-sd-apple.yaml
+-- scripts/
|   +-- topic1/
|   |   +-- object_a_2dgs/
|   |   +-- object_b_text_to_3d/
|   |   +-- object_c_image_to_3d/
|   |   `-- background_garden_2dgs/
|   `-- topic2_act/
`-- src/
    +-- topic1/
    |   `-- nerfacc_pytorch.py
    `-- topic2/
        +-- calvin_dataset.py
        +-- train_act_calvin.py
        +-- eval_zeroshot.py
        `-- plot_losses.py
```

## Environment Setup

The experiments use Python 3.10+ and CUDA-enabled PyTorch. The third-party frameworks are placed under `third_party/`:

```bash
mkdir -p third_party
git clone https://github.com/hbb1/2d-gaussian-splatting third_party/2d-gaussian-splatting
git clone https://github.com/threestudio-project/threestudio third_party/threestudio
git clone https://github.com/guochengqian/Magic123 third_party/Magic123
git clone https://github.com/huggingface/lerobot third_party/lerobot
```

Example ACT environment:

```bash
conda create -n cv-lerobot python=3.12 -y
conda activate cv-lerobot
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e third_party/lerobot
pip install -r scripts/topic2_act/requirements.txt
```

Example text-to-3D environment:

```bash
conda create -n cv-aigc python=3.10 -y
conda activate cv-aigc
pip install -r scripts/topic1/object_b_text_to_3d/requirements.txt
pip install -r third_party/threestudio/requirements.txt
```

## Data Layout

The experiments expect the following local data layout:

```text
data/object_a/                 # multi-view images and COLMAP reconstruction
data/object_c/                 # cup.jpg and input_rgba.png
data/garden/360_v2/garden/     # Mip-NeRF 360 garden scene
data/calvin_splitA/
data/calvin_splitB/
data/calvin_splitC/
data/calvin_splitABC/
data/calvin_splitD_eval/
```

The CALVIN-LeRobot splits are prepared from the teaching-assistant-provided HuggingFace dataset `xiaoma26/calvin-lerobot`:

```bash
python src/topic2/calvin_dataset.py prepare-split --split splitA --data-root data/calvin_splitA
python src/topic2/calvin_dataset.py prepare-split --split splitB --data-root data/calvin_splitB
python src/topic2/calvin_dataset.py prepare-split --split splitC --data-root data/calvin_splitC
python src/topic2/calvin_dataset.py merge-splits --inputs data/calvin_splitA data/calvin_splitB data/calvin_splitC --out data/calvin_splitABC
python src/topic2/calvin_dataset.py verify --data-root data/calvin_splitABC
```

## Topic 1: 2DGS + AIGC

### Object A: Real Multi-view Reconstruction

Object A is reconstructed from real multi-view images. COLMAP is used for camera pose estimation, and 2DGS is used for Gaussian Splatting reconstruction.

```bash
cd third_party/2d-gaussian-splatting
python train.py \
  -s ../../data/object_a_sparse1 \
  -m ../../outputs/object_a_sparse1 \
  --iterations 30000 \
  --save_iterations 30000 \
  --test_iterations 30000 \
  -r 8

python render.py \
  -s ../../data/object_a_sparse1 \
  -m ../../outputs/object_a_sparse1 \
  --iteration 30000 \
  -r 8 \
  --skip_test \
  --skip_mesh
```

The helper scripts used for preprocessing, training, rendering, and reprojection evaluation are under `scripts/topic1/object_a_2dgs/`.

```bash
bash scripts/topic1/object_a_2dgs/run_all.sh
```

### Object B: Text-to-3D Apple

Object B is generated from a text prompt with threestudio DreamFusion. The experiment uses the apple configuration in `configs/dreamfusion-sd-apple.yaml`.

```bash
cd third_party/threestudio
python launch.py \
  --config ../../configs/dreamfusion-sd-apple.yaml \
  --train \
  --gpu 0 \
  tag=red_apple_simple \
  trainer.max_steps=1500
```

The same command is wrapped by:

```bash
bash scripts/topic1/object_b_text_to_3d/train.sh
```

To export a trained run as a mesh:

```bash
cd third_party/threestudio
python launch.py \
  --config outputs/dreamfusion-sd-apple/<run_dir>/configs/parsed.yaml \
  --export \
  --gpu 0 \
  resume=outputs/dreamfusion-sd-apple/<run_dir>/ckpts/last.ckpt \
  system.exporter_type=mesh-exporter \
  system.exporter.fmt=obj
```

### Object C: Single-image-to-3D

Object C is reconstructed from a single image using Magic123. The input image is prepared as `third_party/Magic123/data/hw3_object_c/cup/rgba.png`.

```bash
bash scripts/topic1/object_c_image_to_3d/prepare.sh
bash scripts/topic1/object_c_image_to_3d/smoke_lowmem.sh
bash scripts/topic1/object_c_image_to_3d/train_initial_lowmem.sh
bash scripts/topic1/object_c_image_to_3d/continue_ep0200_lowmem.sh
bash scripts/topic1/object_c_image_to_3d/export_mesh.sh
```

### Background Scene: Garden 2DGS

The background is reconstructed from the Mip-NeRF 360 garden scene with 2DGS:

```bash
bash scripts/topic1/background_garden_2dgs/run_all.sh
```

Equivalent direct training command:

```bash
cd third_party/2d-gaussian-splatting
python train.py \
  -s ../../data/garden/360_v2/garden \
  -m ../../outputs/garden_2dgs \
  --images images_4 \
  -r 1 \
  --iterations 30000 \
  --save_iterations 30000 \
  --test_iterations 30000 \
  --depth_ratio 0 \
  --lambda_normal 0.05
```

The generated assets are then aligned and composed in the reconstructed garden scene for the final multi-view rendering.

## Topic 2: LeRobot ACT

The baseline policy is trained on a single environment, and the joint policy is trained on the combined A+B+C dataset.

```bash
bash scripts/topic2_act/train.sh baseline
bash scripts/topic2_act/train.sh joint
```

The same training can be launched through the Python entry point:

```bash
python src/topic2/train_act_calvin.py --mode baseline
python src/topic2/train_act_calvin.py --mode joint
```

Zero-shot evaluation on environment D:

```bash
bash scripts/topic2_act/eval.sh baseline
bash scripts/topic2_act/eval.sh joint
```

Loss-curve plotting:

```bash
python src/topic2/plot_losses.py --mode abc --log logs/joint.log --output outputs/figures/loss_abc.png
python src/topic2/plot_losses.py --mode combined --baseline-log logs/baseline.log --joint-log logs/joint.log --output outputs/figures/loss_compare.png
```

## Project Outputs

The trained checkpoints, rendered videos, figures, and detailed quantitative analysis are included in the final project materials together with the written report.
