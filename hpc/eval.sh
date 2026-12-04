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

# Phase 3: the seven guidance strengths of WS in src/protgen/models/cfg.py. A set that fails does
# not stop the ones after it, so the job keeps whatever it got through. Phase 2 and the controls
# are already in results/eval/ and do not change.
for w in 0 0.5 1 2 3 5 10
do
    echo "=== cfg_HU_w$w ==="
    uv run --group eval python eval/eval.py --samples "results/sequences/cfg_HU_w$w.csv" --fold
done

# results/eval/ is in .gitignore, so this table is what comes home from the job: one row per
# structure. The real proteins come first and are therefore the TM-score panel, the same 25 of
# them as in results/structure_comparison/ because the panel is drawn with seed 0. Eight sets is
# the most compare_structures.py can colour, and seven strengths plus the panel is exactly eight.
echo "=== comparison ==="
uv run --group eval python eval/compare_structures.py --out results/structure_comparison_cfg \
    --sets real=results/eval/control_real \
           w0=results/eval/cfg_HU_w0 \
           w0.5=results/eval/cfg_HU_w0.5 \
           w1=results/eval/cfg_HU_w1 \
           w2=results/eval/cfg_HU_w2 \
           w3=results/eval/cfg_HU_w3 \
           w5=results/eval/cfg_HU_w5 \
           w10=results/eval/cfg_HU_w10
