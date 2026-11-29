import csv
import rich

import matplotlib.pyplot as plt
import optuna


# One row per trial. study.tell was given the loss after the last epoch, so for a trial that
# overfits the recorded loss is worse than the one the trial actually reached.
def trial_rows(study):
    rows = []

    for trial in study.trials:
        history = trial.user_attrs["history"]
        best = min(history, key=lambda record: record["val_loss"])

        rows.append({"trial": trial.number,
                     "d_model": 64 * trial.params["heads"],
                     "heads": trial.params["heads"],
                     "num_layers": trial.params["num_layers"],
                     "batch_size": 2 ** trial.params["batch_size_exponent"],
                     "dropout": round(trial.params["dropout"], 3),
                     "warmup_steps": trial.params["warmup_steps"],
                     "reported_val_loss": round(trial.value, 4),
                     "best_val_loss": round(best["val_loss"], 4),
                     "best_epoch": int(best["epoch"]),
                     "val_acc_at_best": round(best["val_acc"], 4)})

    return sorted(rows, key=lambda row: row["best_val_loss"])


# csv.DictWriter as in the Python documentation: https://docs.python.org/3/library/csv.html
def write_csv(rows, path):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# Left: the validation curve of every trial, coloured by d_model, with a dot at its minimum.
# Right: the same trials ranked twice, by the loss the study used and by the one actually reached.
def plot_study(study, rows, path):
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))

    smallest = min(row["d_model"] for row in rows)
    largest = max(row["d_model"] for row in rows)

    for trial in study.trials:
        history = trial.user_attrs["history"]
        d_model = 64 * trial.params["heads"]
        colour = plt.cm.viridis((d_model - smallest) / (largest - smallest))

        left.plot([record["epoch"] for record in history],
                  [record["val_loss"] for record in history], color=colour, linewidth=1)

        best = min(history, key=lambda record: record["val_loss"])
        left.plot(best["epoch"], best["val_loss"], "o", color=colour, markersize=5)

    # The first epochs start well above 2.5 and would squash the rest of the picture
    lowest = min(row["best_val_loss"] for row in rows)
    highest = max(row["reported_val_loss"] for row in rows)
    left.set_ylim(lowest - 0.05, highest + 0.1)

    left.set_xlabel("Epoch")
    left.set_ylabel("Validation loss")
    left.set_title("Validation curve per trial (dot = best epoch)")

    # Colour bar: https://matplotlib.org/stable/api/figure_api.html#matplotlib.figure.Figure.colorbar
    scale = plt.cm.ScalarMappable(norm=plt.Normalize(smallest, largest), cmap=plt.cm.viridis)
    figure.colorbar(scale, ax=left).set_label("d_model")

    widths = [row["d_model"] for row in rows]
    right.scatter(widths, [row["reported_val_loss"] for row in rows], color="red", label="last epoch (used by the study)")
    right.scatter(widths, [row["best_val_loss"] for row in rows], color="blue", label="best epoch")
    right.set_xlabel("d_model")
    right.set_ylabel("Validation loss")
    right.set_title("The two rankings disagree")
    right.legend()

    figure.tight_layout()
    figure.savefig(path, dpi=150)


if __name__ == "__main__":
    STORAGE = "sqlite:///logs/tuning_transformer.db"
    STUDY_NAME = "transformer"

    study = optuna.load_study(study_name=STUDY_NAME, storage=STORAGE)
    rows = trial_rows(study)

    write_csv(rows, "results/tuning_transformer.csv")
    plot_study(study, rows, "results/tuning_transformer_curves.png")

    for row in rows:
        rich.print(row)
