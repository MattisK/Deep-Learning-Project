#!/bin/sh
#BSUB -q gpuv100
#BSUB -J eval
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -W 3:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/eval_%J.out
#BSUB -e hpc/logs/eval_%J.err

# Score sample sets on a GPU, structures included:   bsub < hpc/eval.sh
# Submit it from the repository root: every path below is relative to it.
#
# Run `bash hpc/setup_env.sh` once before this, to install the environment and download the
# ESMFold weights. Each set lands in results/eval/<name>/.
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

source hpc/env.sh

export TQDM_DISABLE=1   # the progress bar would fill the .out file with thousands of lines

# What phase 2 still needs: the retrained transformer and the six guidance strengths. A set that
# fails does not stop the ones after it, so the job keeps whatever it got through.
# control_real, control_shuffled and mlp are already in results/eval/ and do not change.
for name in transformer \
            guided_HU_lam0 guided_HU_lam0.25 guided_HU_lam0.5 \
            guided_HU_lam0.75 guided_HU_lam1 guided_HU_lam2
do
    echo "=== $name ==="
    uv run --group eval python eval/eval.py --samples "results/sequences/$name.csv" --fold
done
