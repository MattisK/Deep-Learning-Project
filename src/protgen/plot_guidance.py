import csv
import rich

import matplotlib.pyplot as plt
import torch

from protgen.data import ProteinDataset
from protgen.models.guided_generation import family_fraction
from protgen.models.transformer import TransformerLanguageModel
from protgen.models.transformer_phase2 import Head


# The one row eval.py wrote for a sample set
def read_summary(path):
    with open(path, newline="") as handle:
        return next(csv.DictReader(handle))


def read_sequences(path):
    with open(path, newline="") as handle:
        return [row["sequence"] for row in csv.DictReader(handle)]


# csv.DictWriter as in the Python documentation: https://docs.python.org/3/library/csv.html
def write_csv(rows, path):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# One row per guidance strength: what eval.py measured, plus the family the head predicts.
# The head is the same one that guided the generation, which the report has to say.
def guidance_rows(lambdas, family_name, dataset, model, head):
    rows = []
    family = dataset.fam_to_idx[family_name]

    for lam in lambdas:
        name = f"guided_{family_name}_lam{lam}"
        summary = read_summary(f"results/eval/{name}/summary.csv")
        sequences = read_sequences(f"results/sequences/{name}.csv")

        rows.append({"lambda": float(lam),
                     "n": int(float(summary["n"])),
                     "frac_family": round(family_fraction(sequences, dataset, model, head, family), 4),
                     "mean_plddt": round(float(summary["mean_plddt"]), 2),
                     "nearest_identity_median": round(float(summary["nearest_identity_median"]), 4)})

    return rows


# The trade-off the project asks about: family membership against structural plausibility as the
# guidance strength grows. Two scales on one plot, as in
# https://matplotlib.org/stable/gallery/subplots_axes_and_figures/two_scales.html
def plot_guidance(rows, reference, path):
    lambdas = [row["lambda"] for row in rows]

    figure, left = plt.subplots(figsize=(7, 4.5))
    right = left.twinx()

    left.plot(lambdas, [row["frac_family"] for row in rows], color="blue", marker="o",
              label="fraction in target family")
    left.set_xlabel("Guidance strength")
    left.set_ylabel("Fraction classified as the target family")
    left.set_ylim(0, 1.05)

    right.plot(lambdas, [row["mean_plddt"] for row in rows], color="red", marker="s",
               label="mean pLDDT")
    right.set_ylabel("Mean pLDDT")
    right.set_ylim(0, 100)

    for name, value in reference.items():
        right.axhline(value, color="grey", linestyle="--", linewidth=1)
        right.text(max(lambdas), value + 1.5, name, color="grey", ha="right", fontsize=8)

    left.legend(loc="center left")
    right.legend(loc="lower right")

    figure.tight_layout()
    figure.savefig(path, dpi=150)


if __name__ == "__main__":
    FAMILY = "HU"
    LAMBDAS = ("0", "0.25", "0.5", "0.75", "1", "2")   # the names the sample files were written with

    train_set = ProteinDataset("data/train.csv")

    model = TransformerLanguageModel(train_set.vocab_size, max_len=train_set.max_length)
    model.load_state_dict(torch.load("src/protgen/models/transformer_language_model.ckpt", map_location="cpu"))
    model.eval()

    head = Head()
    head.load_state_dict(torch.load("head.ckpt", map_location="cpu"))
    head.eval()

    rows = guidance_rows(LAMBDAS, FAMILY, train_set, model, head)
    write_csv(rows, "results/guidance_lambda.csv")

    reference = {"real proteins": float(read_summary("results/eval/control_real/summary.csv")["mean_plddt"]),
                 "shuffled": float(read_summary("results/eval/control_shuffled/summary.csv")["mean_plddt"])}
    plot_guidance(rows, reference, "results/guidance_lambda.png")

    for row in rows:
        rich.print(row)
