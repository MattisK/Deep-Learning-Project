import rich

import optuna
import torch
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.models.transformer import TransformerLanguageModel, evaluate, learning_rate, train


if __name__ == "__main__":
    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    rich.print(f"Device: {DEVICE}")

    BATCH_SIZE = 64
    SHUFFLE = True

    NUM_TRIALS = 15
    NUM_STEPS = 10_000
    EVAL_EVERY = 250

    train_set = ProteinDataset("data/train.csv")
    val_set = ProteinDataset("data/val.csv")

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)

    # Gaussian process based Bayesian optimisation, the kind of search notebook 3.4 mentions (Spearmint):
    # https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GPSampler.html
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.GPSampler())

    # Ask-and-tell interface: ask for hyperparameters, train with them, tell Optuna the validation loss
    # https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/009_ask_and_tell.html
    for _ in range(NUM_TRIALS):
        trial = study.ask()

        # d_k is kept at 64 as in the paper, so the number of heads sets the width.
        # This also means d_model % heads == 0 always holds, which MultiHeadedAttention asserts.
        heads = trial.suggest_int("heads", 2, 8)
        d_model = 64 * heads
        d_feed_forward = 4 * d_model                                   # the ratio of the paper's base model (2048 / 512)

        dropout = trial.suggest_float("dropout", 0.0, 0.3)             # table 3 row D in the paper
        num_layers = trial.suggest_int("num_layers", 2, 6)             # N, table 3 row C in the paper
        warmup_steps = trial.suggest_int("warmup_steps", 1_000, 8_000) # section 5.3 in the paper

        model = TransformerLanguageModel(train_set.vocab_size, d_model=d_model, heads=heads,
                                         d_feed_forward=d_feed_forward, num_layers=num_layers,
                                         dropout=dropout, max_len=train_set.max_length).to(DEVICE)

        optimiser = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: learning_rate(step, d_model, warmup_steps))

        # No checkpoint file: a trial is only trained to get its validation loss
        train(model, optimiser, scheduler, train_loader, val_loader, DEVICE, NUM_STEPS, EVAL_EVERY, None)
        val_loss, val_acc = evaluate(model, DEVICE, val_loader)

        rich.print(f"trial={trial.number}, d_model={d_model}, heads={heads}, num_layers={num_layers}, dropout={dropout:.3f}, warmup_steps={warmup_steps}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
        study.tell(trial, val_loss)

    rich.print(f"best trial={study.best_trial.number}, val_loss={study.best_value:.4f}")
    rich.print(study.best_params)