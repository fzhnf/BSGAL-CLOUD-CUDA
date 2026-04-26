# 🚀 BSGAL Quickstart Guide

This guide provides step-by-step instructions to set up the environment, prepare the data (inherited from X-Paste), and run the Generative Active Learning (BSGAL) training and evaluation.

## 1. Environment Setup

We have unified the X-Paste and BSGAL repositories and modernized the dependency management using `uv` for lightning-fast setup.

```bash
# Clone the repository and navigate to it
git clone <repository-url> BSGAL
cd BSGAL

# Sync dependencies and create a virtual environment
uv sync

# Activate the virtual environment
source .venv/bin/activate
```

## 2. Dataset Preparation

Download the [COCO](https://cocodataset.org/#download) and [LVIS](https://www.lvisdataset.org/dataset) datasets. Place them under an accessible directory and export the path:

```bash
export DETECTRON2_DATASETS=/path/to/your/datasets
```

Ensure the folder structure follows the [Detectron2 dataset format](https://github.com/facebookresearch/detectron2/tree/main/datasets).

## 3. Pretrained Backbone Models

Download and convert the pretrained backbone models required for training.

```bash
mkdir -p models
cd models

# ResNet-50
wget https://miil-public-eu.oss-eu-central-1.aliyuncs.com/model-zoo/ImageNet_21K_P/models/resnet50_miil_21k.pth
python ../tools/convert-thirdparty-pretrained-model-to-d2.py --path resnet50_miil_21k.pth

# Swin-L
wget https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224_22k.pth
python ../tools/convert-thirdparty-pretrained-model-to-d2.py --path swin_base_patch4_window7_224_22k.pth

cd ..
```

## 4. Data Generation & Object Pool Filtering (X-Paste Pipeline)

BSGAL utilizes generated data. Follow these steps to generate images, segment foregrounds, and build your object pool.

### A. Generate Images with Stable Diffusion
```bash
cd generation

# Install generation optional dependencies
uv pip install diffusers transformers xformers

python text2im.py \
    --model diffusers \
    --samples 100 \
    --category_file $DETECTRON2_DATASETS/lvis/lvis_v1_train.json \
    --output_dir /mnt/data/LVIS_gen_FG

cd ..
```

### B. Segment Foreground Objects
Use one of the segmentation methods (e.g., CLIPSeg, UFO, U2Net, SelfReformer). Ensure you manually download their models and edit the model path in `export.py` for each method.

```bash
cd segment_methods

# Example using CLIPSeg
python reseg.py \
    --input_dir /mnt/data/LVIS_gen_FG \
    --output_dir /mnt/data/LVIS_gen_FG_segs/ \
    --seg_method clipseg

cd ..
```

### C. Create the Object Pool
Filter the generated objects to build a clean instance pool.

```bash
cd segment_methods

python clean_pool.py \
    --input_dir /mnt/data/LVIS_gen_FG_segs/ \
    --image_dir /mnt/data/LVIS_gen_FG \
    --output_file /mnt/data/LVIS_instance_pools.json \
    --min_clip 21 \
    --min_area 0.05 \
    --max_area 0.95 \
    --tolerance 1

cd ..
```

## 5. Training BSGAL

1. Edit your target configuration file (e.g., `configs/BSGAL/BSGAL_R50.yaml`) to set `INST_POOL_PATH` pointing to your generated `/mnt/data/LVIS_instance_pools.json`.
2. Start the training process:

```bash
# Ensure your virtual environment is active
source .venv/bin/activate

# Launch training with the specific configuration
bash launch.sh --config configs/BSGAL/BSGAL_R50.yaml
```

## 6. Evaluation

To evaluate a trained model, first download the BSGAL pretrained weights from [Here](https://drive.google.com/drive/folders/1ezbXFvmist64wS2tDIvx1EGW_w6V4g-r?usp=drive_link).

```bash
# Ensure your virtual environment is active
source .venv/bin/activate

bash launch.sh \
    --config configs/BSGAL/BSGAL_R50.yaml \
    --eval-only MODEL.WEIGHTS path/to/downloaded/weights.pth
```