import math
import rich
import torch
import torch.nn.functional as F
from tqdm import tqdm

from protgen.data import ProteinDataset
from protgen.metrics.sequences import write_sequences
from protgen.models.transformer import TransformerLanguageModel, to_sequence
from protgen.models.transformer_phase2 import Head


def guided_sample(model, head, family, lam, BOS, PAD, device, batch_size=64, num_steps=128):
    vocab_size = model.linear.out_features
    token_ids = torch.full((batch_size, 1), BOS, dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in tqdm(range(num_steps)):
            log_autoregressive = F.log_softmax(model(token_ids)[:, -1], dim=-1)

            log_guidance = torch.zeros_like(log_autoregressive)
            for token in range(vocab_size):
                candidate = F.pad(token_ids, (0, 1), value=token)
                _, h = model(candidate, return_hidden=True)
                log_guidance[:, token] = F.log_softmax(head(h[:, -1]), dim=-1)[:, family]

            scores = log_autoregressive + lam * log_guidance
            scores[:, [PAD, BOS]] = -math.inf
            next_token = torch.distributions.Categorical(logits=scores).sample()
            token_ids = torch.cat([token_ids, next_token[:, None]], dim=1)

    return token_ids


def family_fraction(sequences, dataset, model, head, family):
    hits = 0
    with torch.no_grad():
        for sequence in sequences:
            sequence = sequence[:127]
            # encode() builds the tensor on the CPU, so it has to follow the model
            tokens = dataset.encode(sequence)[None].to(model.embeddings.weight.device)
            _, h = model(tokens, return_hidden=True)
            hits += int(head(h)[0, len(sequence)].argmax() == family)

    return hits / len(sequences)


if __name__ == "__main__":
    torch.manual_seed(0)

    #DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    DEVICE = torch.device("cpu")

    FAMILY = "HU"
    LAMBDAS = (5, 10, 20, 50, 100, 1000)

    train_set = ProteinDataset("data/train.csv")
    BOS, EOS, PAD = (train_set.vocab[t] for t in ("<BOS>", "<EOS>", "<PAD>"))
    family = train_set.fam_to_idx[FAMILY]

    model = TransformerLanguageModel(train_set.vocab_size, max_len=train_set.max_length).to(DEVICE)
    model.load_state_dict(torch.load("src/protgen/models/transformer_language_model.ckpt", map_location=DEVICE))
    model.eval()

    head = Head().to(DEVICE)
    head.load_state_dict(torch.load("head.ckpt", map_location=DEVICE))
    head.eval()

    for lam in LAMBDAS:
        token_ids = guided_sample(model, head, family, lam, BOS, PAD, DEVICE)
        samples = to_sequence(token_ids, train_set, EOS)
        write_sequences(f"results/sequences/guided_{FAMILY}_lam{lam}.csv",
                        [{"id": f"sample_{i}", "sequence": s} for i, s in enumerate(samples)])
        
        rich.print(f"lambda={lam}: fraction classified as {FAMILY} = {family_fraction(samples, train_set, model, head, family):.3f}")