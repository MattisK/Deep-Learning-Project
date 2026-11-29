import optuna
import rich
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from protgen.data import ProteinDataset
from protgen.models.transformer import TransformerLanguageModel
from protgen.models.transformer_phase2 import Head, classifier_loss, validate


if __name__ == "__main__":
    torch.manual_seed(0)

    #DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    DEVICE = torch.device("cpu")
    rich.print(f"Device: {DEVICE}")

    NUM_TRIALS = 15
    NUM_EPOCHS = 8
    SHUFFLE = True

    train_set = ProteinDataset("data/train.csv")
    val_set = ProteinDataset("data/val.csv")
    PAD = train_set.vocab["<PAD>"]

    transformer_file = Path("src/protgen/models/transformer_language_model.ckpt")

    model = TransformerLanguageModel(train_set.vocab_size, max_len=train_set.max_length).to(DEVICE)
    model.load_state_dict(torch.load(transformer_file, map_location=DEVICE))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.GPSampler())

    for _ in range(NUM_TRIALS):
        trial = study.ask()

        batch_size = 2 ** trial.suggest_int("batch_size_exponent", 5, 7)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        hidden_size = 2 ** trial.suggest_int("hidden_size_exponent", 6, 9)
        num_hidden_layers = trial.suggest_int("num_hidden_layers", 0, 2)
        dropout = trial.suggest_float("dropout", 0.0, 0.3)

        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=SHUFFLE)
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=SHUFFLE)

        head = Head(hidden_size=hidden_size, num_hidden_layers=num_hidden_layers, dropout=dropout).to(DEVICE)
        optimiser = torch.optim.Adam(head.parameters(), lr=lr)

        for _ in range(NUM_EPOCHS):
            for batch in train_loader:
                optimiser.zero_grad()
                loss = classifier_loss(model, head, batch, DEVICE, PAD)
                loss.backward()
                optimiser.step()

        val_loss = validate(model, head, val_loader, DEVICE, PAD)
        rich.print(f"trial={trial.number}, batch_size={batch_size}, lr={lr}, hidden_size={hidden_size}, num_hidden_layers={num_hidden_layers}, dropout={dropout}, val_loss={val_loss}")
        study.tell(trial, val_loss)

    best = study.best_params
    params = {
        "batch_size": 2 ** best["batch_size_exponent"],
        "lr": best["lr"],
        "hidden_size": 2 ** best["hidden_size_exponent"],
        "num_hidden_layers": best["num_hidden_layers"],
        "dropout": best["dropout"],
    }

    rich.print(f"best trial={study.best_trial.number}, val_loss={study.best_value:.4f}")
    rich.print(params)