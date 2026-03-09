#!/bin/bash
# Setup environment for LLM4SE benchmark

echo "Creating 'llm4se' environment..."
if command -v conda &> /dev/null; then
    conda create -y -n llm4se python=3.10
    source $(conda info --base)/etc/profile.d/conda.sh
    conda activate llm4se
else
    echo "Conda not found, using venv..."
    python3 -m venv venv
    source venv/bin/activate
fi

echo "Installing core dependencies..."
# PyTorch with CUDA 12.1 support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# vLLM for rapid inference
pip install vllm

# Ray for process orchestration
pip install ray

# Huggingface, datasets, and utilities
pip install transformers accelerate datasets evaluate
pip install mlflow python-dotenv

echo "Environment setup complete. Use 'conda activate llm4se' or 'source venv/bin/activate'."
