#!/bin/bash
# launch_all.sh — Submit all experiment jobs to SLURM
# Usage: bash launch_all.sh

cd ~/ai-quality

LIMIT=300  # Full SWE-bench Lite
MAX_LEN=4096

echo "Submitting experiment batch at $(date)"

# --- DeepSeek-Coder 6.7B ---
sbatch --export=MODEL="deepseek-ai/deepseek-coder-6.7b-instruct",CONDITION="C1",LIMIT=$LIMIT,MAX_LEN=$MAX_LEN scripts/run_experiments.slurm
sleep 2
sbatch --export=MODEL="deepseek-ai/deepseek-coder-6.7b-instruct",CONDITION="C2",LIMIT=$LIMIT,MAX_LEN=$MAX_LEN scripts/run_experiments.slurm
sleep 2
sbatch --export=MODEL="deepseek-ai/deepseek-coder-6.7b-instruct",CONDITION="C3",LIMIT=$LIMIT,MAX_LEN=$MAX_LEN scripts/run_experiments.slurm
sleep 2

# --- CodeLlama 13B ---
sbatch --export=MODEL="codellama/CodeLlama-13b-Instruct-hf",CONDITION="C1",LIMIT=$LIMIT,MAX_LEN=$MAX_LEN scripts/run_experiments.slurm
sleep 2
sbatch --export=MODEL="codellama/CodeLlama-13b-Instruct-hf",CONDITION="C2",LIMIT=$LIMIT,MAX_LEN=$MAX_LEN scripts/run_experiments.slurm
sleep 2

# --- Qwen2.5-7B ---
sbatch --export=MODEL="Qwen/Qwen2.5-7B-Instruct",CONDITION="C1",LIMIT=$LIMIT,MAX_LEN=$MAX_LEN scripts/run_experiments.slurm
sleep 2
sbatch --export=MODEL="Qwen/Qwen2.5-7B-Instruct",CONDITION="C2",LIMIT=$LIMIT,MAX_LEN=$MAX_LEN scripts/run_experiments.slurm
sleep 2

# --- Llama-3.1-8B ---
sbatch --export=MODEL="meta-llama/Llama-3.1-8B-Instruct",CONDITION="C1",LIMIT=$LIMIT,MAX_LEN=$MAX_LEN scripts/run_experiments.slurm
sleep 2
sbatch --export=MODEL="meta-llama/Llama-3.1-8B-Instruct",CONDITION="C2",LIMIT=$LIMIT,MAX_LEN=$MAX_LEN scripts/run_experiments.slurm

echo "All jobs submitted. Use 'squeue -u \$USER' to monitor."
