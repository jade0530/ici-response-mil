import torch
from torch import nn


class CellEncoder(nn.Sequential):
    def __init__(self, inputs, hidden, embedding, dropout):
        super().__init__(
            nn.Linear(inputs, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, embedding),
            nn.LayerNorm(embedding), nn.GELU(),
        )


def masked_mean(embeddings, mask):
    return embeddings.masked_fill(~mask.unsqueeze(-1), 0).sum(1) / mask.sum(1, keepdim=True)


class PatientClassifier(nn.Linear):
    def __init__(self, embedding):
        super().__init__(embedding, 1)


class S0(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = CellEncoder(config["n_hvg"], config["hidden_dim"],
                                   config["embedding_dim"], config["dropout"])
        self.classifier = PatientClassifier(config["embedding_dim"])

    def transfer_tail(self):
        """Last encoder projection and its layer normalization."""
        return nn.Sequential(self.encoder[4], self.encoder[5])

    def forward(self, cells, mask):
        embeddings = masked_mean(self.encoder(cells), mask)
        return self.classifier(embeddings).squeeze(-1), embeddings
