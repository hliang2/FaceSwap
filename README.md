# 3D-Aware Face Swap with Diffusion

A complete training pipeline for 3D-aware face swapping using Stable Diffusion 1.5, ControlNet, and identity preservation.

## Overview

This project implements pose-aware face swapping where:
- **Source image** provides: identity, face shape, hair, and all appearance
- **Target image(s)** provide: pose, camera viewpoint, and relative size/scale
- **Output** is perfectly aligned to the target's 3D space

The approach uses:
1. **3DDFA_V2** for 3D face reconstruction
2. **ControlNet** for pose guidance via rendered normal maps
3. **ArcFace** identity encoder for identity preservation
4. **SD1.5** as the generative backbone

## Installation

### 1. Install Dependencies

```bash
# Create conda environment
conda create -n faceswap python=3.10
conda activate faceswap

# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install other requirements
pip install -r requirements.txt

# Install PyTorch3D (for rendering)
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
```

### 2. Install 3DDFA_V2

```bash
# Clone 3DDFA_V2
git clone https://github.com/cleardusk/3DDFA_V2.git
cd 3DDFA_V2

# Download pre-trained models
# Follow instructions at: https://github.com/cleardusk/3DDFA_V2#installation
```

### 3. Download ArcFace Model (Optional)

For best identity preservation, download pre-trained ArcFace weights:

```bash
# Using insightface
pip install insightface
# Models will be auto-downloaded on first use
```

Or download manually from [InsightFace Model Zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo)

## Data Preparation

### Directory Structure

Organize your data as follows:

```
data/
├── identity_001/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   ├── img_003.jpg
│   └── ...
├── identity_002/
│   ├── img_001.jpg
│   └── ...
└── ...
```

### Step 1: Extract 3D Parameters

```bash
# Extract 3D face parameters for all images
python extract_3d_params.py \
    --folder ./data \
    --output ./data_params \
    --tddfa_path ./3DDFA_V2
```

This creates `*_params.pkl` files containing:
- 3D face parameters (pose, shape, expression)
- Bounding boxes
- 3D vertices

### Step 2: Create Training Pairs

```bash
# Generate training pairs (self-reenactment within same identity)
python dataset.py \
    --create_pairs \
    --data_root ./data \
    --output pairs_train.json
```

This creates a JSON file with source-target pairs for training.

### Step 3: Verify Data Loading

```bash
# Test that dataset loads correctly
python dataset.py \
    --test_dataset \
    --data_root ./data \
    --pairs_file pairs_train.json
```

## Training

### Basic Training

```bash
# Start training with default settings
python train.py \
    --data_root ./data \
    --pairs_file pairs_train.json \
    --output_dir ./outputs \
    --pretrained_model_name_or_path runwayml/stable-diffusion-v1-5 \
    --resolution 512 \
    --train_batch_size 4 \
    --learning_rate 1e-4 \
    --max_train_steps 100000 \
    --freeze_unet \
    --use_wandb \
    --wandb_project face-swap-3d \
    --run_name experiment_1
```

### Training with Accelerate (Multi-GPU)

```bash
# Configure accelerate
accelerate config

# Train with accelerate
accelerate launch train.py \
    --data_root ./data \
    --pairs_file pairs_train.json \
    --output_dir ./outputs \
    --train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --mixed_precision fp16
```

### Key Arguments

**Data:**
- `--data_root`: Root directory with images
- `--pairs_file`: JSON file with training pairs
- `--resolution`: Image resolution (default: 512)
- `--use_augmentation`: Enable data augmentation

**Model:**
- `--pretrained_model_name_or_path`: SD1.5 checkpoint
- `--arcface_model_path`: Path to ArcFace weights
- `--num_identity_tokens`: Number of identity tokens (default: 4)
- `--freeze_unet`: Freeze UNet and only train ControlNet + Identity Encoder

**Training:**
- `--train_batch_size`: Batch size per device
- `--gradient_accumulation_steps`: Gradient accumulation
- `--learning_rate`: Learning rate (default: 1e-4)
- `--max_train_steps`: Total training steps

**Logging:**
- `--use_wandb`: Enable Weights & Biases logging
- `--log_interval`: Steps between logs
- `--save_interval`: Steps between checkpoints

## Architecture Details

### Pipeline Flow

1. **3D Reconstruction**: Extract 3D parameters from source and target
2. **Parameter Composition**: Combine source identity + target pose
3. **Render Guidance**: Generate normal maps from composed 3D face
4. **Identity Encoding**: Extract identity features via ArcFace
5. **Diffusion**: Generate swapped face with ControlNet + Identity guidance

### Model Components

**ControlNet:**
- Takes rendered normal maps as structural guidance
- Preserves SD1.5 architecture
- Trained from scratch

**Identity Encoder:**
- Uses frozen ArcFace for identity features
- Learnable tokens attend to identity features
- Projects to UNet's cross-attention dimension

**Combined Training:**
- ControlNet learns pose/structure alignment
- Identity Encoder learns identity preservation
- UNet can be frozen or fine-tuned

## Inference

TODO: Add inference script for generating face swaps from trained models.

## Tips & Troubleshooting

### Memory Issues

If you run out of GPU memory:
- Reduce `--train_batch_size`
- Increase `--gradient_accumulation_steps`
- Use `--mixed_precision fp16` or `bf16`
- Reduce `--resolution` to 256 or 384

### Quality Issues

If swapped faces don't preserve identity well:
- Increase `--num_identity_tokens` (try 8 or 16)
- Use better ArcFace model
- Ensure source face crops are high quality
- Check that 3D parameters are extracted correctly

### Pose Alignment Issues

If faces don't align well to target pose:
- Verify normal maps are rendered correctly
- Check 3D parameter extraction quality
- Increase training steps
- Try not freezing UNet (`remove --freeze_unet`)

### Training Instability

If loss is unstable:
- Reduce learning rate
- Increase `--lr_warmup_steps`
- Check that your data pairs are valid
- Ensure all 3D parameters extracted successfully

## Citation

If you use this code, please cite:

```bibtex
@misc{3d-aware-faceswap,
  author = {Your Name},
  title = {3D-Aware Face Swap with Diffusion},
  year = {2025},
}
```

Related works:
- 3DDFA_V2: https://github.com/cleardusk/3DDFA_V2
- ControlNet: https://arxiv.org/abs/2302.05543
- IP-Adapter: https://arxiv.org/abs/2308.06721

## License

This project is for research purposes only.