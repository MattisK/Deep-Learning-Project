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
    def __init__(self, d_model=128, num_families=3):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_families)
        )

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


if __name__ == "__main__":
    torch.manual_seed(0)

    #DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    DEVICE = torch.device("cpu")

    LR = 0.001
    NUM_STEPS = 500
    BATCH_SIZE = 64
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

    step = 0
    with tqdm(total=NUM_STEPS) as tqdm_bar:
        while step < NUM_STEPS:
            for batch in train_loader:
                optimiser.zero_grad()
                loss = classifier_loss(model, head, batch, DEVICE, PAD)
                loss.backward()
                optimiser.step()
                step += 1
                tqdm_bar.update(1)

                if step % 250 == 0:
                    tqdm.write(f"step={step} loss={loss.item()}")

                if step >= NUM_STEPS:
                    break

    torch.save(head.state_dict(), "head.ckpt")
    for sample in (0, 5, 10, 25, 50, 100):
        rich.print(f"sample of {sample}: accuracy={accuracy(val_loader, DEVICE, head, model, sample)}")
    rich.print(f"whole sequence: accuracy={accuracy(val_loader, DEVICE, head, model)}")