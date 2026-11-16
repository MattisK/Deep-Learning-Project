import math

import torch


class MLP(torch.nn.Module):
    """MLP language model akin to Figure 1 in Bengio et al. (2003): the previous `context` tokens
    -> shared embedding -> concatenate -> tanh hidden layer -> logits for the next token.

    Built like the network in notebook 3.4 and the PyTorch tutorial "Build the Neural Network":
    https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html
    """

    def __init__(self, vocab_size, context=3, emb_dim=16, hidden=64): # vocab size = 20+3 (AA + special tokens from make_data), embedding dimension arbitrarily chosen to 16, h =64 arbitrarily chosen
        #TODO: gaussian process to choose hyperparameters
        super().__init__()
        self.context = context
        self.embedding = torch.nn.Embedding(vocab_size, emb_dim)   # 23, emb_dim     (C in Bengio)
        self.flatten = torch.nn.Flatten()                          # concatenates the `context` embeddings
        self.linear = torch.nn.Sequential(
            torch.nn.Linear(context * emb_dim, hidden),            # 3*emb_dim, h    (H, d in Bengio)
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, vocab_size),                   # h, 23 possible next tokens   (U, b in Bengio)
        )

        # Initialisation as in notebook 3.4: Xavier Glorot weights and zero biases (Xavier is made for tanh)
        for layer in self.linear:
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.xavier_normal_(layer.weight)
                torch.nn.init.constant_(layer.bias, 0)

    def forward(self, x):
        # x: [N, context] token ids of the previous `context` tokens
        x = self.embedding(x)    # [N, context, emb_dim]
        x = self.flatten(x)      # [N, context * emb_dim]
        logits = self.linear(x)  # [N, vocab_size], raw logits like in notebook 3.4 (CrossEntropyLoss does the softmax)
        return logits

    @torch.no_grad()
    def sample(self, BOS, PAD, batch_size=1, num_steps=128, temperature=1.0):
        # Start from `context` <BOS> tokens, the same front padding the training windows get.
        token_ids = torch.full((batch_size, self.context), BOS, device=self.embedding.weight.device, dtype=torch.long)

        for _ in range(num_steps):
            logits_t = self.forward(token_ids[:, -self.context:]) / temperature   # [B, vocab_size]
            logits_t[:, [PAD, BOS]] = -math.inf
            tokens_t = torch.distributions.Categorical(logits=logits_t).sample()  # [B]
            token_ids = torch.cat([token_ids, tokens_t[:, None]], dim=1)

        return token_ids[:, self.context:]
