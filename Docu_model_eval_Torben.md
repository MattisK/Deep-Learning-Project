Step 1: Train model and get .csv
MLP:
    uv run python src/protgen/training.py
Transformer: 
    Interactive: 
    sxm2sh
    nvidia-smi
    export CUDA_VISIBLE_DEVICES=1
    source .venv/bin/activate
    uv run python src/protgen/models/transformer.py
Step 2: Create references to compare 
    uv run python eval/make_controls.py --num 256
Step 3: Run evaluation on all sequences   
    uv run python eval/eval.py --samples results/sequences/mlp.csv
    uv run python eval/eval.py --samples results/sequences/control_real.csv
    uv run python eval/eval.py --samples results/sequences/control_shuffled.csv
    uv run python eval/eval.py --samples results/sequences/transformer.csv 
        valid: whether the sequence is non-empty and contains only the 20 standard amino acids.
        nearest_identity: the percent identity to the closest training sequence, found by aligning against all of them. Near 1 means copying and low means novel.
        is_unique: whether the sequence appears for the first time in your set, so duplicates are caught.
Step 4: Folding
Option 1: Interactive
    sxm2sh
    nvidia-smi
    export CUDA_VISIBLE_DEVICES=1
    bash hpc/run_eval.sh results/sequences/control_real.csv
    bash hpc/run_eval.sh results/sequences/control_shuffled.csv
    bash hpc/run_eval.sh results/sequences/mlp.csv
    bash hpc/run_eval.sh results/sequences/transformer.csv   
    Leave GPU: Exit
Option 2: Job
    bsub < hpc/eval.sh
Step 5: Structure comparison
    uv run --group eval python eval/compare_structures.py --out results/structure_comparison \
    --sets real=results/eval/control_real shuffled=results/eval/control_shuffled \
           mlp=results/eval/mlp transformer=results/eval/transformer
