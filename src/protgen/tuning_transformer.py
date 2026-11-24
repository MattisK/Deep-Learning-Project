import rich

import optuna
import torch
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.models.transformer import TransformerLanguageModel, learning_rate, train


if __name__ == "__main__":
    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    rich.print(f"Device: {DEVICE}")

    SHUFFLE = True

    NUM_TRIALS = 15
    NUM_EPOCHS = 100      # at batch size 64 that is 100 * (16020 // 64) = 25000 steps, which is NUM_STEPS

    train_set = ProteinDataset("data/train.csv")
    val_set = ProteinDataset("data/val.csv")

    # Gaussian process based Bayesian optimisation, the kind of search notebook 3.4 mentions (Spearmint):
    # https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GPSampler.html
    # The sqlite storage keeps the trials on disk, so a crashed study can be resumed:
    # https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/001_rdb.html
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.GPSampler(),
                                storage="sqlite:///logs/tuning_transformer.db",
                                study_name="transformer", load_if_exists=True)

    # Ask-and-tell interface: ask for hyperparameters, train with them, tell Optuna the validation loss
    # https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/009_ask_and_tell.html
    for _ in range(NUM_TRIALS):
        trial = study.ask()

        # Batch size is not given by the paper: it batches by about 25000 tokens, not by a
        # number of sequences. Powers of two keep the search to one integer.
        batch_size = 2 ** trial.suggest_int("batch_size_exponent", 5, 7)   # 32, 64 or 128

        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=SHUFFLE)
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=SHUFFLE)

        # The same number of passes over the data for every trial, whatever the batch size
        steps_per_epoch = len(train_set) // batch_size
        num_steps = NUM_EPOCHS * steps_per_epoch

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
        history = train(model, optimiser, scheduler, train_loader, val_loader, DEVICE, num_steps, steps_per_epoch, None)

        # The best epoch, not the last one. The final training in transformer.py keeps the
        # checkpoint of the best epoch too, so this is the number the trials should be ranked on.
        best = min(history, key=lambda record: record["val_loss"])
        val_loss, val_acc = best["val_loss"], best["val_acc"]

        trial.set_user_attr("history", history)   # the curves of the trial, kept in the database

        rich.print(f"trial={trial.number}, batch_size={batch_size}, d_model={d_model}, heads={heads}, num_layers={num_layers}, dropout={dropout:.3f}, warmup_steps={warmup_steps}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
        study.tell(trial, val_loss)

    rich.print(f"best trial={study.best_trial.number}, val_loss={study.best_value:.4f}")
    rich.print(study.best_params)