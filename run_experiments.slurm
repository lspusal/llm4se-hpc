#!/bin/bash
#SBATCH --job-name=llm4se_eval
#SBATCH --output=results/slurm_%j.out
#SBATCH --error=results/slurm_%j.err
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8

# Activate environment
source ~/ai-quality/venv/bin/activate

cd ~/ai-quality

# Parse arguments from sbatch --export
MODEL=${MODEL:-"deepseek-ai/deepseek-coder-6.7b-instruct"}
CONDITION=${CONDITION:-"C1"}
LIMIT=${LIMIT:-50}
MAX_LEN=${MAX_LEN:-4096}

echo "=============================="
echo "LLM4SE Experiment"
echo "Model: $MODEL"
echo "Condition: $CONDITION"
echo "Tasks: $LIMIT"
echo "Max context: $MAX_LEN"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU:"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "=============================="

mkdir -p results

python src/main.py \
    --condition $CONDITION \
    --model $MODEL \
    --limit $LIMIT \
    --max-model-len $MAX_LEN \
    --gpu-util 0.90

echo "=============================="
echo "Finished at: $(date)"
echo "=============================="
