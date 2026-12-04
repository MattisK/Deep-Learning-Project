#!/bin/sh
#BSUB -q gpuv100
#BSUB -J cfg
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -W 2:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/cfg_%J.out
#BSUB -e hpc/logs/cfg_%J.err

# Phase 3, the conditional transformer:   bsub < hpc/cfg.sh
# Submit it from the repository root: every path below is relative to it.
#
# It trains from scratch, then writes conditional_transformer_scratch.ckpt,
# results/conditional_training_history.csv and one results/sequences/cfg_HU_w<w>.csv per w in WS,
# and prints the fraction of each set the family head calls HU. hpc/eval.sh folds those sets.
#
# A separate script from hpc/train.sh only because of the walltime above: the 24 hours that script
# asks for would queue this behind every short job on the cluster.
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

source hpc/env.sh

export TQDM_DISABLE=1   # the progress bar would fill the .out file with thousands of lines

uv run python src/protgen/models/cfg.py
