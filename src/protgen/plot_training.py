import csv
import rich

import matplotlib.pyplot as plt


# A history file written by write_history in transformer.py: one row per epoch
def read_history(path):
    history = []

    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            history.append({key: float(value) for key, value in row.items()})

    return history


# Two panels like results/mlp_training_curves.png, made with the pyplot interface also used in
# eval/compare_structures.py: https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html
def plot_history(history, path):
    epochs = [record["epoch"] for record in history]

    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))

    left.plot(epochs, [record["train_loss"] for record in history], color="red", label="Train Loss")
    left.plot(epochs, [record["val_loss"] for record in history], color="blue", label="Val Loss")
    left.set_xlabel("Epoch")
    left.set_ylabel("Loss")
    left.legend()

    right.plot(epochs, [record["train_acc"] for record in history], color="red", label="Train Acc")
    right.plot(epochs, [record["val_acc"] for record in history], color="blue", label="Val Acc")
    right.set_xlabel("Epoch")
    right.set_ylabel("Accuracy")
    right.legend()

    figure.savefig(path)


if __name__ == "__main__":
    # One line per model, so the MLP can be plotted the same way once it writes a history file
    HISTORIES = [("results/transformer_training_history.csv", "results/transformer_training_curves.png")]

    for history_file, figure_file in HISTORIES:
        plot_history(read_history(history_file), figure_file)
        rich.print(f"{history_file} -> {figure_file}")
