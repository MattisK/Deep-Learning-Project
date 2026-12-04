#!/bin/sh
#BSUB -q gpuv100
#BSUB -J eval_lambda
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -W 3:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/eval_lambda_%J.out
#BSUB -e hpc/logs/eval_lambda_%J.err

# The upper half of the phase 2 guidance sweep:   bsub < hpc/eval_lambda.sh
# Submit it from the repository root: every path below is relative to it.
#
# Lambda 0 to 2 was folded on 30 November. These six sets have sequences in results/sequences/ and
# no structures at all. Family membership already saturates at lambda 1, so what is left to
# measure up here is what over-guiding costs the structure.
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

source hpc/env.sh

export TQDM_DISABLE=1   # the progress bar would fill the .out file with thousands of lines

for lam in 5 10 20 50 100 1000
do
    echo "=== guided_HU_lam$lam ==="
    uv run --group eval python eval/eval.py --samples "results/sequences/guided_HU_lam$lam.csv" --fold
done

# The sweep as one table, with the real proteins first and therefore as the TM-score panel - the
# same 25 of them as in results/structure_comparison/, because the panel is drawn with seed 0.
# Eight sets is the most compare_structures.py can colour, so lambda 50 to 1000 are folded but
# left out of this table; their pLDDT is in their own summary.csv.
echo "=== comparison ==="
uv run --group eval python eval/compare_structures.py --out results/structure_comparison_lambda \
    --sets real=results/eval/control_real \
           lam0=results/eval/guided_HU_lam0 \
           lam0.5=results/eval/guided_HU_lam0.5 \
           lam1=results/eval/guided_HU_lam1 \
           lam2=results/eval/guided_HU_lam2 \
           lam5=results/eval/guided_HU_lam5 \
           lam10=results/eval/guided_HU_lam10 \
           lam20=results/eval/guided_HU_lam20
