#!/bin/bash
#BSUB -J run_model
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 00:10
#BSUB -o hpc/logs/run_model.out
#BSUB -e hpc/logs/run_model.err

export UV_CACHE_DIR=$BLACKHOLE/.uv-cache
export UV_PROJECT_ENVIRONMENT=$BLACKHOLE/venv

cd $HOME/Deep-Learning-Project
uv run src/protgen/models/mlp.py