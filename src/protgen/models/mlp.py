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

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

class MLP(torch.nn.Module):
    def __init__(self, vocab_size, context=3, emb_dim=16, hidden=64): # vocab size = 20+3 (AA + special tokens from make_data), embedding dimension arbitrarily chosen to 16, h =64 arbitrarily chosen
        #TODO: gaussian process to choose hyperparameters
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, emb_dim)   # 23, emb_dim
        self.flatten = torch.nn.Flatten()
        self.linear = torch.nn.Sequential(
            torch.nn.Linear(context * emb_dim, hidden),            # 3*emb_dim, h
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, vocab_size),                   # h, 23 possible next tokens
        )

    def forward(self, x):
        x = self.embedding(x)    # following https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html
        x = self.flatten(x)      
        logits = self.linear(x)  
        return logits            

model = MLP(train_data.vocab_size).to(device)
print(model)

print(f"Model structure: {model}\n\n")

for name, param in model.named_parameters():
    print(f"Layer: {name} | Size: {param.size()} | Values : {param[:2]} \n")

X = torch.randint(0, train_data.vocab_size, (4, 3), device=device) # for examples of 3 tokens
logits = model(X)
print(logits.shape)                                  # torch.Size([4, 23])
pred_probab = torch.nn.Softmax(dim=1)(logits)
y_pred = pred_probab.argmax(1)
print(f"Predicted next token: {y_pred}")
