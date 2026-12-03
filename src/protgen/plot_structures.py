"""The two figures that read the folded structures: the unconditional models, and the guidance sweep.

Both are drawn from the per-structure table eval/compare_structures.py writes, one row per
structure, rather than from the PDB files. That is not a stylistic choice:
results/eval/transformer/pdb/ in this checkout is older than its own eval.csv - it holds the
structures of the transformer as it was before it was retrained, and 237 of its 256 files do not
even have the length of the sequence they are named after. The table in
results/structure_comparison/ was written by the cluster run that folded the retrained model, it
is the one that agrees with eval.csv, and every number here comes from it.

Figure 3, the unconditional models against the two controls:

  A  pLDDT against identity to the nearest training sequence. Confidence grows with similarity to
     the training data, so two sets are only comparable at comparable identity.
  B  where along the chain the confidence sits, from the three regions the table records.
  C  the best TM-score of each structure against a fixed panel of 25 real structures.

Figure 7, what classifier guidance does to the structures:

  A  the confidence of each structure, as a distribution rather than the single mean the table
     reports: guidance can raise the mean while producing a set that is confident about the
     wrong thing.
  B  compactness, the radius of gyration over the 2.2 N^0.38 a globular protein of that length
     would have. About 1 is a folded domain and well above it is an extended chain - but the
     guided family is the exception that makes the generic line useless here: real HU proteins
     have a protruding arm and sit at 1.50 themselves, so the reference drawn beside the boxes is
     the real proteins *of the target family*, not the textbook 1.0.
  C  the fold itself: the best TM-score against the same panel. TM > 0.5 is conventionally the
     same fold.

It reads every results/structure_comparison*/ directory there is, so folding more of the sweep on
the cluster extends figure 7 without a change here.

    uv run python src/protgen/plot_structures.py   # -> both figures
"""

import rich
from pathlib import Path

import numpy as np
import pandas as pd

from protgen import figures
from protgen.data import ProteinDataset
from protgen.plot_guidance import STRUCTURE_DIRS

REGIONS = [("plddt_first15", "first 15"), ("plddt_core", "core"), ("plddt_last15", "last 15")]


def read_structures(directories=STRUCTURE_DIRS):
    frames = [pd.read_csv(Path(d, "structures.csv")) for d in directories
              if Path(d, "structures.csv").exists()]
    if not frames:
        raise SystemExit("no structures.csv anywhere in " + ", ".join(STRUCTURE_DIRS))

    # The same set can be in several comparisons - the real control is in all of them, because it
    # provides the TM-score panel - and a structure is one row, not one per run it appeared in.
    return pd.concat(frames, ignore_index=True).drop_duplicates(["set", "id"], keep="first")


# The real structures of one family. The control CSV does not say which family a sequence is, so
# it is looked up in the split the controls were drawn from - they are those proteins, unchanged.
def real_family(structures, family, control="results/eval/control_real/eval.csv",
                split="data/test.csv"):
    frame = ProteinDataset(split).df
    family_of = dict(zip(frame.sequence.str.upper(), frame.family))
    real = structures[structures.set == "real"].merge(
        pd.read_csv(control)[["id", "sequence"]], on="id", how="left")

    return real[real.sequence.str.upper().map(family_of) == family]


def lambda_sets(structures):
    found = {name for name in structures.set.unique() if name.startswith("lam")}
    return sorted(found, key=lambda name: float(name[3:]))


def box(axis, values, positions, colors, width=0.62):
    artists = axis.boxplot(values, positions=positions, widths=width, patch_artist=True,
                           showfliers=False, medianprops={"color": figures.INK, "lw": 1.4},
                           whiskerprops={"color": figures.AXIS}, capprops={"color": figures.AXIS},
                           boxprops={"edgecolor": figures.AXIS, "lw": 0.8})

    for patch, color in zip(artists["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)


def plot_strengths(structures, names, labels, colors, reference, family, name):
    figures.style()
    figure, (left, middle, right) = figures.plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")

    groups = [structures[structures.set == n] for n in names]
    positions = np.arange(len(names))
    palette = [colors[n] for n in names]

    box(left, [g.mean_plddt.values for g in groups], positions, palette)
    left.set_ylabel("Mean pLDDT per structure")
    left.set_ylim(0, 100)
    left.set_title("A  Confidence")

    box(middle, [g.rg_norm.values for g in groups], positions, palette)
    for value, label, style in ((1.0, "compact globular protein", ":"),
                                (reference.rg_norm.median(), f"real {family} proteins", "--")):
        middle.axhline(value, color=figures.MUTED, lw=1, ls=style)
        middle.text(0.99, value, f" {label} ", color=figures.MUTED, fontsize=8, ha="right",
                    va="bottom", transform=middle.get_yaxis_transform())

    middle.set_ylabel("Radius of gyration / $2.2\\,N^{0.38}$")
    middle.set_title("B  Compactness")

    for n, color in zip(names, palette):
        tm = np.sort(structures[(structures.set == n) & ~structures.in_panel].best_tm.dropna().values)
        if len(tm):
            right.step(tm, np.arange(1, len(tm) + 1) / len(tm), where="post", color=color, lw=2,
                       label=labels[n])

    right.axvline(0.5, color=figures.MUTED, lw=1, ls="--")
    right.text(0.51, 0.97, "TM = 0.5\nsame fold", color=figures.MUTED, fontsize=9, va="top")
    right.set(xlabel="Best TM-score to the panel of real structures",
              ylabel="Cumulative fraction of structures", xlim=(0, 1), ylim=(0, 1.02))
    right.set_title("C  Fold similarity to real proteins")
    right.legend(loc="upper left", fontsize=9)

    for axis in (left, middle):
        axis.set_xticks(positions, [labels[n] for n in names], rotation=30, ha="right")
        axis.grid(axis="x", visible=False)

    return figures.save(figure, name)


def plot_models(structures, names, labels, name):
    figures.style()
    figure, (left, middle, right) = figures.plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")

    bins = np.arange(0, 1.0001, 0.05)

    for set_name in names:
        colour = figures.SET_COLORS[set_name]
        group = structures[(structures.set == set_name) & structures.nearest_identity.notna()]

        left.scatter(group.nearest_identity, group.mean_plddt, s=9, color=colour, alpha=0.25,
                     linewidths=0)
        index = np.digitize(group.nearest_identity, bins)
        medians = [(group[index == i].nearest_identity.median(), group[index == i].mean_plddt.median())
                   for i in np.unique(index) if np.sum(index == i) >= 10]
        if medians:
            left.plot(*zip(*medians), color=colour, lw=2, marker="o", ms=6,
                      markeredgecolor=figures.SURFACE, markeredgewidth=1.5)

        middle.plot(range(len(REGIONS)), [group[key].median() for key, _ in REGIONS], color=colour,
                    lw=2, marker="o", ms=6, label=labels[set_name])

        tm = np.sort(structures[(structures.set == set_name) & ~structures.in_panel].best_tm.dropna().values)
        right.step(tm, np.arange(1, len(tm) + 1) / len(tm), where="post", color=colour, lw=2,
                   label=labels[set_name])

    left.set(xlabel="Identity to nearest training sequence", ylabel="Mean pLDDT", xlim=(0, 1),
             ylim=(20, 100))
    left.set_title("A  pLDDT against similarity to the training data")

    middle.set(ylabel="Median pLDDT of the region", ylim=(20, 100))
    middle.set_xticks(range(len(REGIONS)), [label for _, label in REGIONS])
    middle.set_xlabel("Region of the chain (N $\\rightarrow$ C)")
    middle.set_title("B  Where the confidence sits")
    middle.legend(loc="center right")

    right.axvline(0.5, color=figures.MUTED, lw=1, ls="--")
    right.text(0.51, 0.97, "TM = 0.5\nsame fold", color=figures.MUTED, fontsize=9, va="top")
    right.set(xlabel="Best TM-score to 25 real structures",
              ylabel="Cumulative fraction of structures", xlim=(0, 1), ylim=(0, 1.02))
    right.set_title("C  Fold similarity to real proteins")

    return figures.save(figure, name)


if __name__ == "__main__":
    FAMILY = "HU"
    MODELS = {"real": "real proteins", "shuffled": "shuffled control", "mlp": "MLP",
              "transformer": "transformer"}

    structures = read_structures()

    for set_name in MODELS:
        group = structures[structures.set == set_name]
        rich.print(f"{set_name:12} n={len(group)} mean pLDDT={group.mean_plddt.mean():.2f}")

    paths = plot_models(structures, list(MODELS), MODELS, "fig3_structures_phase1")

    lambdas = lambda_sets(structures)
    names = ["real", "transformer", *lambdas]
    labels = {"real": "real", "transformer": "unguided",
              **{n: f"$\\lambda$={n[3:]}" for n in lambdas}}
    colors = {"real": figures.SET_COLORS["real"], "transformer": figures.SET_COLORS["transformer"],
              **figures.lambda_colors(lambdas)}

    reference = real_family(structures, FAMILY)
    rich.print(f"real {FAMILY}: n={len(reference)}, median rg_norm={reference.rg_norm.median():.3f}")

    paths += plot_strengths(structures, names, labels, colors, reference, FAMILY,
                            "fig7_structures_phase2")

    rich.print(f"[green]Wrote {', '.join(str(p) for p in paths)}")
