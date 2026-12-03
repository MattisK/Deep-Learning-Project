import rich
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.metrics.sequences import write_sequences
from protgen.models.mlp import MLP
from protgen.models.transformer import to_sequence


# The windows the MLP is trained on, split out of mlp_loss because evaluate_models.py needs the
# logits and the targets rather than the loss they are reduced to.
def mlp_windows(model, batch, BOS):
    x, x_shifted, _, lengths = batch

    T = int(lengths.max()) + 2

    x = x[:, :T]
    x_shifted = x_shifted[:, :T]

    # Pad the front with <BOS> so the first residues also have `context` previous tokens:
    # [BOS, r1, r2, ...] -> [BOS, BOS, BOS, r1, r2, ...] for context = 3
    x = F.pad(x, (model.context - 1, 0), value=BOS)

    windows = x.unfold(1, model.context, 1)                     # [B, T, context]   window t = the `context` tokens up to x[t]

    return windows.reshape(-1, model.context), x_shifted.reshape(-1)   # target t = x[t+1]


# The MLP version of language_model_loss in transformer.py (eq. 2 and eq. 7 in the project description).
# The transformer predicts each position from the whole prefix, the MLP only from the previous
# `context` tokens, so the batch is first cut into windows of `context` tokens.
def mlp_loss(model, batch, device, BOS):
    windows, targets = mlp_windows(model, batch, BOS)

    logits = model(windows.to(device))                          # [B*T, vocab_size]

    return F.cross_entropy(logits, targets.to(device), ignore_index=IGNORE_INDEX)


def validate(model, device, val_loader, BOS):
    model.eval()

    with torch.no_grad():
        losses = [mlp_loss(model, batch, device, BOS).item() for batch in val_loader]

    model.train()

    return sum(losses) / len(losses)


# The training loop from the week 6 notebook. It is a function so tuning.py can use the same loop for every trial.
def train(model, optimiser, train_loader, device, BOS, num_steps):
    step = 0
    epoch = 0
    model.train()
    with tqdm(total=num_steps) as tqdm_bar:
        while step < num_steps:
            for batch in train_loader:
                optimiser.zero_grad()

                loss = mlp_loss(model, batch, device, BOS)
                loss.backward()

                optimiser.step()
                step += 1

                tqdm_bar.update(1)

                if step >= num_steps:
                    break

            epoch += 1


if __name__ == "__main__":
    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    rich.print(f"Device: {DEVICE}")

    BATCH_SIZE = 64
    SHUFFLE = True

    RETRAIN = True

    # Hyperparameters, best trial from tuning.py
    EMB_DIM = 20
    HIDDEN = 512
    LEARNING_RATE = 6.9e-4
    NUM_STEPS = 25_000

    train_set = ProteinDataset("data/train.csv")
    val_set = ProteinDataset("data/val.csv")
    rich.print(train_set)

    BOS, EOS, PAD = (train_set.vocab[t] for t in ("<BOS>", "<EOS>", "<PAD>"))

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)

    checkpoint_file = Path("mlp_language_model.ckpt")
    model = MLP(train_set.vocab_size, emb_dim=EMB_DIM, hidden=HIDDEN).to(DEVICE)

    if checkpoint_file.exists() and not RETRAIN:
        model.load_state_dict(torch.load(checkpoint_file, map_location=DEVICE))

    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)

    train(model, optimiser, train_loader, DEVICE, BOS, NUM_STEPS)
    rich.print(f"val_loss={validate(model, DEVICE, val_loader, BOS)}")

    torch.save(model.state_dict(), checkpoint_file)

    model.eval()
    samples = to_sequence(model.sample(BOS=BOS, PAD=PAD, batch_size=256, num_steps=128, temperature=1.0), train_set, EOS)
    write_sequences("results/sequences/mlp.csv", [{"id": f"sample_{i}", "sequence": s} for i, s in enumerate(samples)])
