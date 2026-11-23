import math
import rich
from pathlib import Path
from tqdm import tqdm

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
    def __init__(self, vocab_size, d_model=128, heads=4, d_feed_forward=512, num_layers=4, dropout=0.1, max_len=129):
        super(TransformerLanguageModel, self).__init__()
        self.d_model = d_model
        self.embeddings = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, dropout, max_len)
        self.layers = nn.ModuleList([TransformerLayer(d_model, heads, d_feed_forward, dropout) for _ in range(num_layers)])
        self.linear = nn.Linear(d_model, vocab_size)


    def forward(self, token_ids, return_hidden=False):
        T = token_ids.size(1)
        ones = torch.ones(T, T, device=token_ids.device)
        mask = torch.tril(ones)[None]
        h = self.pos(self.embeddings(token_ids))

        for layer in self.layers:
            h = layer(h, mask)

        logits = self.linear(h)
        return (logits, h) if return_hidden else logits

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


# This helper function is based on eq. 2 and eq. 7 in the project description
def language_model_loss(model, batch, device):
    x, x_shifted, _, lengths = batch

    T = int(lengths.max()) + 2

    x = x[:, :T].to(device)
    x_shifted = x_shifted[:, :T].to(device)

    logits = model(x)

    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), x_shifted.reshape(-1), ignore_index=IGNORE_INDEX)


def validate(model, device, val_loader):
    model.eval()

    with torch.no_grad():
        losses = [language_model_loss(model, batch, device).item() for batch in val_loader]

    model.train()

    return sum(losses) / len(losses)


if __name__ == "__main__":
    torch.manual_seed(0)

    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    rich.print(f"Device: {DEVICE}")

    BATCH_SIZE = 64
    SHUFFLE = True

    RETRAIN = True

    LEARNING_RATE = 3e-4
    NUM_STEPS = 20_000

    train_set = ProteinDataset("data/train.csv")
    val_set = ProteinDataset("data/val.csv")
    rich.print(train_set)

    BOS, EOS, PAD = (train_set.vocab[t] for t in ("<BOS>", "<EOS>", "<PAD>"))

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)

    checkpoint_file = Path("src/protgen/models/transformer_language_model.ckpt")
    model = TransformerLanguageModel(train_set.vocab_size, max_len=train_set.max_length).to(DEVICE)

    if checkpoint_file.exists() and not RETRAIN:
        model.load_state_dict(torch.load(checkpoint_file, map_location=DEVICE))

    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)
    # TODO maybe use AdamW?
    # TODO add lr-scheduler

    step = 0
    epoch = 0
    best_val = float("inf")
    model.train()
    with tqdm(total=NUM_STEPS) as tqdm_bar:
        while step < NUM_STEPS:
            for batch in train_loader:
                optimiser.zero_grad()

                loss = language_model_loss(model, batch, DEVICE)
                loss.backward()

                optimiser.step()
                step += 1

                tqdm_bar.update(1)

                if step % 250 == 0:
                    val_loss = validate(model, DEVICE, val_loader)
                    rich.print(f"step={step}, val_loss={val_loss}")
                    if val_loss < best_val:                      # save only when validation improves
                        best_val = val_loss
                        torch.save(model.state_dict(), checkpoint_file)

                if step >= NUM_STEPS:
                    break

            epoch += 1

    model.load_state_dict(torch.load(checkpoint_file, map_location=DEVICE))
    model.eval()
    samples = to_sequence(model.sample(BOS=BOS, PAD=PAD, batch_size=256, num_steps=128, temperature=1.0, prevent_repetitions=False), train_set, EOS)
    write_sequences("results/sequences/transformer.csv", [{"id": f"sample_{i}", "sequence": s} for i, s in enumerate(samples)])
