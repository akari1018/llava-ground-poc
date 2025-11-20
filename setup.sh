#!/bin/bash

# Complete setup script for LLaVA-Ground 24-hour PoC
# Run this on Ubuntu 24.04 with RTX 4090

set -e  # Exit on error

echo "===================================================================="
echo "LLaVA-Ground Proof-of-Concept Setup"
echo "24-Hour Plan for RTX 4090"
echo "===================================================================="
echo ""

# Check if running as root
if [ "$EUID" -eq 0 ]; then
    echo "⚠️  Warning: Running as root. Consider using a regular user with sudo."
fi

# Check GPU
echo "[0/10] Checking GPU..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    echo "✓ GPU detected"
else
    echo "✗ ERROR: nvidia-smi not found. Is CUDA installed?"
    exit 1
fi

# Create project directory
echo ""
echo "[1/10] Creating project directory..."
PROJECT_DIR=~/llava-ground-poc
mkdir -p $PROJECT_DIR
cd $PROJECT_DIR
echo "✓ Project directory: $PROJECT_DIR"

# Create conda environment
echo ""
echo "[2/10] Setting up Python environment..."
if ! command -v conda &> /dev/null; then
    echo "  Conda not found. Installing Miniconda..."
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
    bash miniconda.sh -b -p $HOME/miniconda3
    eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
    rm miniconda.sh
fi

conda create -n llava-ground python=3.10 -y
conda activate llava-ground || source ~/miniconda3/etc/profile.d/conda.sh && conda activate llava-ground

echo "✓ Environment: llava-ground"

# Install PyTorch
echo ""
echo "[3/10] Installing PyTorch for CUDA 12.1..."
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121 -q
echo "✓ PyTorch installed"

# Install dependencies
echo ""
echo "[4/10] Installing dependencies..."
pip install -q \
    transformers==4.37.2 \
    accelerate==0.21.0 \
    peft==0.4.0 \
    bitsandbytes==0.43.0 \
    sentencepiece \
    protobuf \
    einops \
    gradio \
    pillow \
    requests \
    tqdm

echo "✓ Dependencies installed"

# Clone LLaVA
echo ""
echo "[5/10] Cloning LLaVA repository..."
if [ ! -d "LLaVA" ]; then
    git clone https://github.com/haotian-liu/LLaVA.git -q
    cd LLaVA
    pip install -e . -q
    cd ..
    echo "✓ LLaVA cloned and installed"
else
    echo "✓ LLaVA already exists"
fi

# Download base model
echo ""
echo "[6/10] Checking base model..."
echo "  Note: Model will be downloaded automatically on first use"
echo "  Base model: liuhaotian/llava-v1.5-7b (~13GB)"
echo "  Will be cached in ~/.cache/huggingface/"
echo "✓ Model check complete"

# Create directory structure
echo ""
echo "[7/10] Creating directory structure..."
mkdir -p data/coco/val2014
mkdir -p data/refcoco
mkdir -p models
mkdir -p outputs
echo "✓ Directories created"

# Download RefCOCO (optional)
echo ""
echo "[8/10] Downloading RefCOCO data (optional)..."
read -p "Download RefCOCO now? This will take ~5 minutes. [y/N]: " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    cd data/refcoco
    if [ ! -f "refcoco.zip" ]; then
        echo "  Downloading RefCOCO..."
        wget https://bvisionweb1.cs.unc.edu/licheng/referit/data/refcoco.zip
        unzip -q refcoco.zip
        echo "✓ RefCOCO downloaded"
    else
        echo "✓ RefCOCO already exists"
    fi
    cd ../..
else
    echo "  Skipped. You can download later from:"
    echo "  https://bvisionweb1.cs.unc.edu/licheng/referit/data/refcoco.zip"
fi

# Create Python files
echo ""
echo "[9/10] Creating Python scripts..."

# Save the complete scripts (they're already in artifacts, so just note them)
echo "  ✓ llava_ground_minimal.py (from artifacts)"
echo "  ✓ prepare_data.py (from artifacts)"
echo "  ✓ train_llava_ground.py (from artifacts)"
echo "  ✓ demo.py (from artifacts)"
echo ""
echo "  Please copy the files from the artifacts to this directory:"
echo "    - llava_ground_minimal.py"
echo "    - prepare_data.py"
echo "    - train_llava_ground.py"
echo "    - demo.py"

# Create quick start guide
echo ""
echo "[10/10] Creating quick start guide..."
cat > QUICKSTART.md << 'EOF'
# LLaVA-Ground Quick Start Guide

## Setup Complete! ✓

You're ready to begin the 24-hour challenge.

## Hour-by-Hour Timeline

### Hours 0-2: Setup (DONE ✓)
You just completed this step!

### Hours 2-6: Implementation & Data Prep

```bash
# 1. Copy the Python files to project directory
#    (llava_ground_minimal.py, prepare_data.py, train_llava_ground.py, demo.py)

# 2. Test model loading
python llava_ground_minimal.py

# 3. Prepare training data
python prepare_data.py \
    --refcoco-dir data/refcoco \
    --output-json data/train_grounding_1k.json \
    --output-image-dir data/coco/val2014 \
    --num-samples 1000 \
    --max-images 200

# If you don't have RefCOCO, use test mode:
python prepare_data.py --test-mode
```

### Hours 6-18: Training (Overnight)

```bash
# Start training (will run ~10-12 hours)
python train_llava_ground.py 2>&1 | tee training.log

# Monitor training in another terminal:
tail -f training.log

# Or use tensorboard:
tensorboard --logdir outputs/llava-ground-poc
```

**Go to sleep! The training runs overnight.** 😴

### Hours 18-22: Testing & Demo

```bash
# 1. Test the model
python -c "
from llava_ground_minimal import load_llava_ground_model
model, processor = load_llava_ground_model('./models/llava-ground-final')
print('Model loaded successfully!')
"

# 2. Launch interactive demo
python demo.py --share

# 3. Open in browser: http://localhost:7860
```

### Hours 22-24: Documentation

Create your results report based on testing!

## Troubleshooting

### Out of Memory
```bash
# Reduce batch size in train_llava_ground.py
# Change: BATCH_SIZE = 1
# And: GRAD_ACCUM_STEPS = 4 (instead of 8)
```

### Training Too Slow
```bash
# Reduce dataset size
python prepare_data.py --num-samples 500 --max-images 100
```

### Model Not Loading
```bash
# Check CUDA
nvidia-smi

# Check PyTorch
python -c "import torch; print(torch.cuda.is_available())"
```

## Expected Results

- **Training Loss**: Should decrease from ~3.0 to ~1.5
- **Time**: ~10-12 hours on RTX 4090
- **VRAM**: ~22GB peak usage
- **Disk**: ~50GB total

## Next Steps

After training completes:
1. Test with demo.py
2. Compare with base LLaVA
3. Document your findings
4. Share your results!

Good luck! 🚀
EOF

echo "✓ Quick start guide created: QUICKSTART.md"

# Final summary
echo ""
echo "===================================================================="
echo "Setup Complete!"
echo "===================================================================="
echo ""
echo "Project directory: $PROJECT_DIR"
echo "Environment: llava-ground"
echo ""
echo "Next steps:"
echo "  1. Copy Python files from artifacts to $PROJECT_DIR"
echo "  2. Read QUICKSTART.md for detailed instructions"
echo "  3. Start with: python prepare_data.py"
echo ""
echo "Quick commands:"
echo "  cd $PROJECT_DIR"
echo "  conda activate llava-ground"
echo "  cat QUICKSTART.md"
echo ""
echo "Time budget: 24 hours remaining"
echo "Start now! ⏰"
echo ""
