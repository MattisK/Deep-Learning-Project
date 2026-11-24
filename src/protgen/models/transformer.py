import math
import rich
from pathlib import Path
from tqdm import tqdm

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.metrics.sequences import write_sequences


# Sources for the following classes and function: PositionalEncoding, attention, MultiHeadedAttention
# taken directly from the week 6 notebook on transformers.

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5_000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10_000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)


    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

    
def attention(query, key, value, mask=None, dropout=None):
    "Compute 'Scaled Dot Product Attention'"
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -math.inf)
    p_attn = F.softmax(scores, dim = -1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn


class MultiHeadedAttention(nn.Module):
    """A simple Multi-head attention layer."""
    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        # We assume d_v always equals d_k
        self.d_k = d_model // h
        self.h = h
        self.linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.attn = None # store the attention maps
        self.dropout = nn.Dropout(p=dropout)


    def forward(self, query, key, value, mask=None):
        nbatches = query.size(0)
        if mask is not None:
            # Same mask applied to all h heads.
            mask = mask.unsqueeze(1)

        # 1) Do all the linear projections in batch from d_model => h x d_k
        query, key, value = [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2) for l, x in zip(self.linears, (query, key, value))]

        # 2) Apply attention on all the projected vectors in batch.
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        # 3) "Concat" using a view and apply a final linear. 
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)

        return self.linears[-1](x)


# The following is classes is based on the model descriped in the paper "Attention is all you need".

class TransformerLayer(nn.Module):
    def __init__(self, d_model, heads, d_feed_forward, dropout):
        super(TransformerLayer, self).__init__()
        self.attention = MultiHeadedAttention(heads, d_model, dropout)

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_feed_forward),
            nn.ReLU(),
            nn.Linear(d_feed_forward, d_model)
        )

        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)


    def forward(self, hidden, mask):
        hidden = self.layer_norm1(hidden + self.dropout(self.attention(hidden, hidden, hidden, mask)))

        return self.layer_norm2(hidden + self.dropout(self.feed_forward(hidden)))


class TransformerLanguageModel(nn.Module):
    def __init__(self, vocab_size, d_model=512, heads=8, d_feed_forward=512, num_layers=4, dropout=0.1, max_len=129): # heads, d_feed_forward and D_model chosen as in the paper
        super(TransformerLanguageModel, self).__init__()
        self.d_model = d_model
        self.embeddings = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, dropout, max_len)
        self.layers = nn.ModuleList([TransformerLayer(d_model, heads, d_feed_forward, dropout) for _ in range(num_layers)])
        self.linear = nn.Linear(d_model, vocab_size)


    def forward(self, token_ids):
        T = token_ids.size(1)
        ones = torch.ones(T, T, device=token_ids.device)
        mask = torch.tril(ones)[None]
        h = self.pos(self.embeddings(token_ids) * math.sqrt(self.d_model)) # multiply by sqrt(d_model) as in the paper
        
        for layer in self.layers:
            h = layer(h, mask)

        return self.linear(h)

    # sample is inspired by the notebook version for the RNN
    def sample(self, BOS, PAD, batch_size=1, num_steps=128, temperature=1.0, prevent_repetitions=False):
        token_ids = torch.full((batch_size, 1), BOS, device=self.embeddings.weight.device, dtype=torch.long)

        for t in tqdm(range(num_steps)):
            logits = self.forward(token_ids)
            logits_t = logits[:, -1:] / temperature
            logits_t[:, :, [PAD, BOS]] = -math.inf     #like the MLP sampler
            if prevent_repetitions and t > 0:
                # mask the last generated tokens to avoid repetitions
                logits_t.scatter_(index=token_ids[:,-1:, None], dim=2, value=-math.inf)
            p_wt = torch.distributions.Categorical(logits=logits_t)
            tokens_t = p_wt.sample()
            token_ids = torch.cat([token_ids, tokens_t], dim=1)

        return token_ids


# Next follows some helper functions

def to_sequence(token_ids, dataset, EOS):
    sequences = []

    for row in token_ids.tolist():
        if EOS in row:
            row = row[:row.index(EOS)]

        sequences.append(dataset.decode(row))

    return sequences


# Equation 3 in "Attention is all you need": the learning rate rises linearly for warmup_steps
# steps and then falls with the inverse square root of the step number.
def learning_rate(step, d_model, warmup_steps):
    step = max(step, 1)    # LambdaLR starts at step 0, which has no inverse square root
    return d_model ** -0.5 * min(step ** -0.5, step * warmup_steps ** -1.5)


# This helper function is based on eq. 2 and eq. 7 in the project description.
# It also returns the logits and the targets, so the accuracy costs no second forward pass.
def language_model_loss(model, batch, device):
    x, x_shifted, _, lengths = batch

    T = int(lengths.max()) + 2

    x = x[:, :T].to(device)
    x_shifted = x_shifted[:, :T].to(device)

    logits = model(x)

    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x_shifted.reshape(-1), ignore_index=IGNORE_INDEX)

    return loss, logits, x_shifted


# Next-token accuracy: how often the argmax over the logits is the target token. The padding
# positions carry IGNORE_INDEX and are left out, like in the loss.
def token_accuracy(logits, targets):
    keep = targets != IGNORE_INDEX
    correct = (logits.argmax(-1)[keep] == targets[keep]).sum().item()
    return correct, int(keep.sum())


def evaluate(model, device, loader):
    model.eval()

    losses = []
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            loss, logits, targets = language_model_loss(model, batch, device)
            losses.append(loss.item())
            batch_correct, batch_total = token_accuracy(logits, targets)
            correct += batch_correct
            total += batch_total

    model.train()

    return sum(losses) / len(losses), correct / total


# The training loop, outside __main__ so tuning_transformer.py can use the same loop for every
# trial, like train() in training.py does for the MLP. Every eval_every steps it records the
# training averages since the last record together with the validation numbers.
def train(model, optimiser, scheduler, train_loader, val_loader, device, num_steps, eval_every, checkpoint_file):
    history = []
    step = 0
    best_val = float("inf")
    run_loss = 0.0
    run_correct = 0
    run_total = 0

    model.train()
    with tqdm(total=num_steps) as tqdm_bar:
        while step < num_steps:
            for batch in train_loader:
                optimiser.zero_grad()

                loss, logits, targets = language_model_loss(model, batch, device)
                loss.backward()

                optimiser.step()
                scheduler.step()
                step += 1

                tqdm_bar.update(1)

                batch_correct, batch_total = token_accuracy(logits, targets)
                run_loss += loss.item()
                run_correct += batch_correct
                run_total += batch_total

                if step % eval_every == 0:
                    val_loss, val_acc = evaluate(model, device, val_loader)
                    train_loss = run_loss / eval_every
                    train_acc = run_correct / run_total

                    history.append({"epoch": step / eval_every, "train_loss": train_loss,
                                    "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc})
                    rich.print(f"step={step}, train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

                    run_loss, run_correct, run_total = 0.0, 0, 0

                    if checkpoint_file is not None and val_loss < best_val:   # save only when validation improves
                        best_val = val_loss
                        torch.save(model.state_dict(), checkpoint_file)

                if step >= num_steps:
                    break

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
    torch.manual_seed(0)

    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    rich.print(f"Device: {DEVICE}")

    BATCH_SIZE = 128
    SHUFFLE = True

    RETRAIN = True

    # Best trial from logs/tuning_transformer.db, ranked on its best epoch (trial 14, val_loss 1.5672).
    # d_model / heads = 64, the d_k the paper uses (section 3.2.2)
    D_MODEL = 192
    HEADS = 3
    D_FEED_FORWARD = 4*192
    NUM_LAYERS = 6
    DROPOUT = 0.161

    WARMUP_STEPS = 1_000
    NUM_EPOCHS = 100        # the same budget the trials in tuning_transformer.py are given

    train_set = ProteinDataset("data/train.csv")
    val_set = ProteinDataset("data/val.csv")
    rich.print(train_set)

    # Derived as in tuning_transformer.py, so the winning trial transfers directly
    steps_per_epoch = len(train_set) // BATCH_SIZE
    num_steps = NUM_EPOCHS * steps_per_epoch

    BOS, EOS, PAD = (train_set.vocab[t] for t in ("<BOS>", "<EOS>", "<PAD>"))

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)

    checkpoint_file = Path("src/protgen/models/transformer_language_model.ckpt")
    model = TransformerLanguageModel(train_set.vocab_size, d_model=D_MODEL, heads=HEADS,
                                     d_feed_forward=D_FEED_FORWARD, num_layers=NUM_LAYERS,
                                     dropout=DROPOUT, max_len=train_set.max_length).to(DEVICE)

    if checkpoint_file.exists() and not RETRAIN:
        model.load_state_dict(torch.load(checkpoint_file, map_location=DEVICE))

    # LambdaLR multiplies the optimiser's own lr by the factor it is given, so the base lr is 1.0
    # and learning_rate() is the absolute learning rate of equation 3.
    # https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LambdaLR.html
    optimiser = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9) # as in the paper
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: learning_rate(step, D_MODEL, WARMUP_STEPS))

    history = train(model, optimiser, scheduler, train_loader, val_loader, DEVICE, num_steps, steps_per_epoch, checkpoint_file)
    plot_history(history, "results/transformer_training_curves.png")

    model.load_state_dict(torch.load(checkpoint_file, map_location=DEVICE))
    model.eval()
    samples = to_sequence(model.sample(BOS=BOS, PAD=PAD, batch_size=256, num_steps=128, temperature=1.0, prevent_repetitions=False), train_set, EOS)
    write_sequences("results/sequences/transformer.csv", [{"id": f"sample_{i}", "sequence": s} for i, s in enumerate(samples)])