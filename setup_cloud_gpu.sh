#!/bin/bash
# Setup script for cloud GPU instances (AWS, GCP, Azure)
# Run this on a GPU instance with CUDA support

set -e  # exit on error

echo "=========================================="
echo "Setting up SST evaluation system on GPU..."
echo "=========================================="

# Check if we're on a GPU instance
if command -v nvidia-smi &> /dev/null; then
    echo "✓ NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "⚠ Warning: nvidia-smi not found. GPU may not be available."
fi

# Install system dependencies
echo ""
echo "Installing system dependencies..."
sudo apt-get update -qq
sudo apt-get install -y python3.11 python3.11-venv python3-pip git wget unzip

# Create venv with Python 3.11
echo ""
echo "Creating virtual environment..."
python3.11 -m venv venv
source venv/bin/activate

# Upgrade pip and build tools
echo ""
echo "Upgrading pip and build tools..."
pip install --upgrade pip wheel setuptools Cython

# Install PyTorch with CUDA support (CUDA 12.1)
echo ""
echo "Installing PyTorch with CUDA support..."
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Verify CUDA is available
echo ""
echo "Verifying CUDA availability..."
python -c "import torch; print(f'✓ PyTorch: {torch.__version__}'); print(f'✓ CUDA available: {torch.cuda.is_available()}'); print(f'✓ CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

# Install other dependencies
echo ""
echo "Installing Python dependencies (this may take a few minutes)..."
# Install numpy first with version constraint for nemo compatibility
pip install "numpy>=1.22.0,<1.24"
pip install transformers soundfile pandas pyyaml sacrebleu tornado "tqdm==4.64.1" matplotlib
# Install nemo with no-build-isolation to avoid dependency conflicts
pip install "nemo-toolkit[asr]>=1.23.0" --no-build-isolation

# Install SimulEval
echo ""
echo "Installing SimulEval..."
if [ -d "SimulEval" ]; then
    echo "SimulEval directory found, installing..."
    cd SimulEval && pip install -e . && cd ..
else
    echo "Cloning SimulEval..."
    git clone https://github.com/facebookresearch/SimulEval.git
    cd SimulEval && pip install -e . && cd ..
fi

# Final verification
echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "GPU Status:"
python -c "import torch; print(f'  CUDA available: {torch.cuda.is_available()}'); print(f'  GPU count: {torch.cuda.device_count() if torch.cuda.is_available() else 0}'); print(f'  GPU name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
echo ""
echo "Next steps:"
echo "  1. Upload your dataset: iwslt_dataset/ folder"
echo "  2. Create source/target files if needed"
echo "  3. Run: source venv/bin/activate && python run.py"
echo ""

