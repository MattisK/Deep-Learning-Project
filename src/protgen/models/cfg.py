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

        # The gap is the whole point of this model: it is how many nats per token the label is
        # worth. A gap near zero means the network has learned to ignore the label, and then
        # classifier-free guidance has nothing to amplify, whatever w is set to.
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


# The cheapest check that the model uses the label at all, and the one to run before spending an
# hour on generation. Nearly every protein starts with M, so the first token says nothing; the
# second one says a lot, because 41 % of the HU proteins in data/train.csv have N there against
# 17 % of the training set as a whole. If these two rows are equal, the label is being ignored.
def label_effect(model, dataset, device, family="HU"):
    tokens = torch.tensor([[dataset.vocab["<BOS>"], dataset.vocab["M"]]], device=device)
    residues = [dataset.vocab[r] for r in "NTAIS"]

    with torch.no_grad():
        rows = {}
        for name, label in ((family, dataset.fam_to_idx[family]), ("no label", NULL)):
            labels = torch.full((1,), label, dtype=torch.long, device=device)
            probabilities = F.softmax(model(tokens, labels)[0, -1], dim=-1)
            rows[name] = [float(probabilities[r]) for r in residues]

    rich.print(f"residue 2 after 'M':   {'  '.join(f'{r:>5}' for r in 'NTAIS')}")
    for name, values in rows.items():
        rich.print(f"  {name:>8}:           {'  '.join(f'{v:5.3f}' for v in values)}")
    rich.print(f"  data says HU/all:     0.410/0.173 for N\n")

    return max(abs(a - b) for a, b in zip(*rows.values()))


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
    # Fine-tuning the finished unconditional model taught it to ignore the label: it starts from a
    # solution in which the label is pure noise, and the fastest way down from there is to become
    # invariant to it. The first version of this script did that and ended with a gap of 0.008
    # nats, a model whose conditional and unconditional predictions were identical to six
    # decimals, and guidance that moved the target family from 0.31 to at best 0.56. Training from
    # scratch gives the label a reason to be used from the first step.
    FROM_SCRATCH = True

    # The recipe that trained the unconditional model in transformer.py: Adam at lr 1.0 scaled by
    # the warm-up schedule of equation 3, rather than a flat 1e-4.
    D_MODEL = 192
    LR = 1.0
    WARMUP_STEPS = 1_000
    EPOCHS = 100
    PATIENCE = 10
    P_DROP = 0.15

    PHASE1_FILE = "src/protgen/models/transformer_language_model.ckpt"
    # A new name, so the checkpoint of the earlier run is still there to compare against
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

    # Before generating anything: does the label change the prediction at all?
    if label_effect(model, train_set, DEVICE, FAMILY) < 0.02:
        rich.print("[red]The label barely changes the prediction - guidance has nothing to "
                   "amplify. Train longer rather than generating.")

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