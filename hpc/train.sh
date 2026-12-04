#!/bin/sh
#BSUB -q gpuv100
#BSUB -J train
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o hpc/logs/train_%J.out
#BSUB -e hpc/logs/train_%J.err

# Submit your training run to a GPU queue:   bsub < hpc/train.sh
# Submit it from the repository root: every path below is relative to it.
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

source hpc/env.sh   # uv on the PATH, caches off the home quota

mkdir -p logs   # the study database lives here, and logs/ is gitignored so a clone has none

export TQDM_DISABLE=1   # the progress bar would fill the .out file with thousands of lines
export MPLBACKEND=Agg   # a compute node has no display, so matplotlib must not look for one

# Uncomment the one run you want. Both checkpoints are finished and committed, so leaving these
# commented is deliberate: an accidental `bsub < hpc/train.sh` would otherwise overwrite one.

# Phase 1, the final run with the winning hyperparameters from the study. Overwrites
# src/protgen/models/transformer_language_model.ckpt.
#uv run python src/protgen/models/transformer.py

# Phase 3, the conditional transformer. It writes the seven results/sequences/cfg_HU_w*.csv that
# hpc/eval.sh folds. Set TRAIN = False in cfg.py first if the checkpoint is already there, so that
# this only samples.
#uv run python src/protgen/models/cfg.py

# The Optuna study. It writes logs/tuning_transformer.db, which outlives the job: if the job runs
# out of walltime, submit this again and the study carries on from the trials already in there.
#uv run python src/protgen/tuning_transformer.py
