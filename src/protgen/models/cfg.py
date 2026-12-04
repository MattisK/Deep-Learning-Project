import math
import rich
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.metrics.sequences import write_sequences

from protgen.models.transformer import (TransformerLanguageModel, learning_rate, to_sequence,
                                        write_history)
from protgen.models.transformer_phase2 import Head, accuracy


NUM_FAMILIES = 3
NULL = NUM_FAMILIES


class ConditionalTransformer(TransformerLanguageModel):
    def __init__(self, vocab_size, **kwargs):
        super().__init__(vocab_size, **kwargs)

        self.label_embedding = nn.Embedding(NUM_FAMILIES + 1, self.d_model)


    def forward(self, token_ids, labels):
        T = token_ids.size(1)
        ones = torch.ones(T, T, device=token_ids.device)
        mask = torch.tril(ones)[None]
        h = (self.embeddings(token_ids) + self.label_embedding(labels).unsqueeze(1)) * math.sqrt(self.d_model)
        h = self.pos(h)

        for layer in self.layers:
            h = layer(h, mask)

        return self.linear(h)


def language_model_loss(model, batch, device, p_drop):
    x, x_shifted, y, lenghts = batch

    T = int(lenghts.max()) + 2

    x = x[:, :T].to(device)
    x_shifted = x_shifted[:, :T].to(device)
    y = y.to(device)

    drop = torch.rand(len(y), device=device) < p_drop
    y = torch.where(drop, torch.full_like(y, NULL), y)

    logits = model(x, y)

    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), x_shifted.reshape(-1), ignore_index=IGNORE_INDEX)


def validate(model, loader, device, p_drop):
    model.eval()

    with torch.no_grad():
        losses = [language_model_loss(model, batch, device, p_drop).item() for batch in loader]

    model.train()

    return sum(losses) / len(losses)


def train(model, train_loader, val_loader, optimiser, scheduler, num_epochs, patience, p_drop,
          device, save_file):
    best_val = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = []

    model.train()
    for epoch in range(num_epochs):
        for batch in tqdm(train_loader, desc=f"epoch {epoch}"):
            optimiser.zero_grad()
            loss = language_model_loss(model, batch, device, p_drop)
            loss.backward()
            optimiser.step()
            if scheduler is not None:
                scheduler.step()

        conditional = validate(model, val_loader, device, 0.0)
        unconditional = validate(model, val_loader, device, 1.0)
        val_loss = (conditional + unconditional) / 2

        history.append({"epoch": epoch, "val_conditional": conditional,
                        "val_unconditional": unconditional, "gap": unconditional - conditional})
        rich.print(f"epoch={epoch}, val_conditional={conditional:.4f}, "
                   f"val_unconditional={unconditional:.4f}, gap={unconditional - conditional:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
            torch.save(model.state_dict(), save_file)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)

    return history


def cfg_sample(model, family, w, BOS, PAD, device, batch_size=64, num_steps=128):
    token_ids = torch.full((batch_size, 1), BOS, device=device)
    conditional = torch.full((batch_size,), family, device=device)
    unconditional = torch.full((batch_size,), NULL, device=device)

    with torch.no_grad():
        for _ in tqdm(range(num_steps)):
            log_conditional = F.log_softmax(model(token_ids, conditional)[:, -1], dim=-1)
            log_unconditional = F.log_softmax(model(token_ids, unconditional)[:, -1], dim=-1)

            scores = (1 + w) * log_conditional - w * log_unconditional
            scores[:, [PAD, BOS]] = -math.inf
            next_token = torch.distributions.Categorical(logits=scores).sample()
            token_ids = torch.cat([token_ids, next_token.unsqueeze(1)], dim=1)

    return token_ids


def family_fraction(sequences, dataset, model, head, family, device):
    total = 0.0
    with torch.no_grad():
        for sequence in sequences:
            sequence = sequence[:127]
            token_ids = dataset.encode(sequence)[None].to(device)
            _, h = model(token_ids, return_hidden=True)
            total += int(head(h)[0, len(sequence)].argmax() == family)

    return total / len(sequences)


if __name__ == "__main__":
    torch.manual_seed(0)

    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    FAMILY = "HU"
    WS = (0, 0.5, 1, 2, 3, 5, 10)
    BATCH_SIZE = 128
    SHUFFLE = True

    TRAIN = True
    FROM_SCRATCH = True

    D_MODEL = 192
    LR = 1.0
    WARMUP_STEPS = 1_000
    EPOCHS = 100
    PATIENCE = 10
    P_DROP = 0.15

    PHASE1_FILE = "src/protgen/models/transformer_language_model.ckpt"
    CONDITIONAL_FILE = "conditional_transformer_scratch.ckpt"

    train_set = ProteinDataset("data/train.csv")
    val_set = ProteinDataset("data/val.csv")

    BOS, EOS, PAD = (train_set.vocab[t] for t in ("<BOS>", "<EOS>", "<PAD>"))
    family = train_set.fam_to_idx[FAMILY]

    model = ConditionalTransformer(train_set.vocab_size, max_len=train_set.max_length).to(DEVICE)

    if not FROM_SCRATCH:
        model.load_state_dict(torch.load(PHASE1_FILE, map_location=DEVICE), strict=False)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

    if TRAIN:
        optimiser = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.98), eps=1e-9)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimiser, lambda step: learning_rate(step, D_MODEL, WARMUP_STEPS))

        history = train(model, train_loader, val_loader, optimiser, scheduler, EPOCHS, PATIENCE,
                        P_DROP, DEVICE, CONDITIONAL_FILE)
        write_history(history, "results/conditional_training_history.csv")
    else:
        model.load_state_dict(torch.load(CONDITIONAL_FILE, map_location=DEVICE))

    model.eval()

    transformer = TransformerLanguageModel(train_set.vocab_size, max_len=train_set.max_length).to(DEVICE)
    transformer.load_state_dict(torch.load(PHASE1_FILE, map_location=DEVICE))
    transformer.eval()

    head = Head().to(DEVICE)
    head.load_state_dict(torch.load("head.ckpt", map_location=DEVICE))
    head.eval()
    
    for w in WS:
        cfg = cfg_sample(model, family, w, BOS, PAD, DEVICE)
        samples = to_sequence(cfg, train_set, EOS)
        write_sequences(f"results/sequences/cfg_{FAMILY}_w{w}.csv",
                        [{"id": f"sample_{i}", "sequence": s} for i, s in enumerate(samples)])
        rich.print(f"w={w}: fraction classified as {FAMILY} = {family_fraction(samples, train_set, transformer, head, family, DEVICE)}")