import rich
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

from protgen.models.transformer import TransformerLanguageModel
from protgen.data import IGNORE_INDEX, ProteinDataset


class Head(nn.Module):
    def __init__(self, d_model=192, hidden_size=512, num_hidden_layers=2, dropout=0.3, num_families=3):
        super().__init__()

        layers = [] 
        size = d_model
        
        for _ in range(num_hidden_layers):
            layers += [nn.Linear(size, hidden_size), nn.ReLU(), nn.Dropout(dropout)]
            size = hidden_size

        layers.append(nn.Linear(size, num_families))
        self.net = nn.Sequential(*layers)

    def forward(self, hidden):
        return self.net(hidden)


def classifier_loss(model, head, batch, device, pad):
    x, _, y, lengths = batch

    T = int(lengths.max()) + 2

    x = x[:, :T].to(device)
    y = y.to(device)

    with torch.no_grad():
        _, h = model(x, return_hidden=True)

    logits = head(h)
    targets = y[:, None].expand(-1, T).clone()
    targets[x == pad] = IGNORE_INDEX

    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=IGNORE_INDEX)


def hidden(x, model):
    with torch.no_grad():
        return model(x, return_hidden=True)[1]


def accuracy(val_loader, device, head, model, sample=None):
    correct = 0
    total = 0
    with torch.no_grad():
        for x, _, y, lengths in val_loader:
            x = x.to(device)
            y = y.to(device)
            pred = head(hidden(x, model)).argmax(-1)

            for i in range(len(x)):
                position = lengths[i] if sample is None else sample

                if lengths[i] >= position:
                    correct += int(pred[i, position] == y[i])
                    total += 1

    return correct / total


def validate(model, head, val_loader, device, pad):
    head.eval()

    with torch.no_grad():
        losses = [classifier_loss(model, head, batch, device, pad).item() for batch in val_loader]

    head.train()

    return sum(losses) / len(losses)


if __name__ == "__main__":
    torch.manual_seed(0)

    #DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    DEVICE = torch.device("cpu")

    LR = 0.00154
    NUM_STEPS = 50
    BATCH_SIZE = 128
    PATIENCE = 5
    SHUFFLE = True

    train_set = ProteinDataset("data/train.csv")
    val_set = ProteinDataset("data/val.csv")
    PAD = train_set.vocab["<PAD>"]

    transformer_file = Path("src/protgen/models/transformer_language_model.ckpt")

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=SHUFFLE)

    model = TransformerLanguageModel(train_set.vocab_size, max_len=train_set.max_length).to(DEVICE)
    model.load_state_dict(torch.load(transformer_file, map_location=DEVICE))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    head = Head().to(DEVICE)
    optimiser = torch.optim.Adam(head.parameters(), lr=LR)

    best_val = float("inf")
    best_state = None
    epochs_without_improvement = 0

    head.train()
    for epoch in range(NUM_STEPS):
        for batch in tqdm(train_loader, desc=f"epoch {epoch}"):
            optimiser.zero_grad()
            loss = classifier_loss(model, head, batch, DEVICE, PAD)
            loss.backward()
            optimiser.step()

        val_loss = validate(model, head, val_loader, DEVICE, PAD)
        rich.print(f"epoch={epoch}, train_loss={loss.item()}, val_loss={val_loss}")

        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.clone() for key, value in head.state_dict().items()}
            epochs_without_improvement = 0
            torch.save(head.state_dict(), "head.ckpt")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break

    head.load_state_dict(best_state)
    head.eval()
    torch.save(head.state_dict(), "head.ckpt")
    for sample in (0, 5, 10, 25, 50, 100):
        rich.print(f"sample of {sample}: accuracy={accuracy(val_loader, DEVICE, head, model, sample)}")
    rich.print(f"whole sequence: accuracy={accuracy(val_loader, DEVICE, head, model)}")