import rich

import optuna
import torch
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.models.mlp import MLP
from protgen.training import train, validate


if __name__ == "__main__":
    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    rich.print(f"Device: {DEVICE}")

    BATCH_SIZE = 64
    SHUFFLE = True

    NUM_TRIALS = 20
    NUM_STEPS = 25_000   # same as in training.py, so a trial is trained like the final model

    train_set = ProteinDataset("data/train.csv")
    val_set = ProteinDataset("data/val.csv")

    BOS = train_set.vocab["<BOS>"]

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)

    # Gaussian process based Bayesian optimisation, the kind of search notebook 3.4 mentions (Spearmint):
    # https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GPSampler.html
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.GPSampler())

    # Ask-and-tell interface: ask for hyperparameters, train with them, tell Optuna the validation loss
    # https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/009_ask_and_tell.html
    for _ in range(NUM_TRIALS):
        trial = study.ask()

        emb_dim = trial.suggest_int("emb_dim", 2, 32)             # m in Bengio
        hidden = trial.suggest_int("hidden", 32, 512, log=True)   # h in Bengio
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

        model = MLP(train_set.vocab_size, emb_dim=emb_dim, hidden=hidden).to(DEVICE)
        optimiser = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)

        train(model, optimiser, train_loader, DEVICE, BOS, NUM_STEPS)
        val_loss = validate(model, DEVICE, val_loader, BOS)

        rich.print(f"trial={trial.number}, emb_dim={emb_dim}, hidden={hidden}, lr={lr:.5f}, val_loss={val_loss:.4f}")
        study.tell(trial, val_loss)

    rich.print(f"best trial={study.best_trial.number}, val_loss={study.best_value:.4f}")
    rich.print(study.best_params)
