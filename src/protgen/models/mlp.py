import torch
from protgen.data import ProteinDataset

train_data = ProteinDataset("data/train.csv")
val_data = ProteinDataset("data/val.csv")
print(train_data)
# ProteinDataset(num_samples=16020, vocab_size=23, num_classes=3, max_length=129)

x, x_shifted, y, length = train_data[0]
train_loader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)

for x, x_shifted, y, length in train_loader:
    ...

print("hello")