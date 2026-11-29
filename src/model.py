import torch
import torch.nn as nn

from src.config import DROPOUT, EMBED_DIM, HIDDEN_DIM, MAX_VOCAB_SIZE, NUM_LAYERS, PAD_IDX


class MovieRatingLSTM(nn.Module):
    """LSTM network that predicts a 1.0 to 10.0 movie rating from tokenized review text."""

    def __init__(
        self,
        vocab_size: int = MAX_VOCAB_SIZE,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        pad_idx: int = PAD_IDX,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx,
        )
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        _, (hidden, _) = self.lstm(embedded)  # hidden shape: (num_layers, batch_size, hidden_dim)
        last_hidden = self.dropout(hidden[-1])  # (batch_size, hidden_dim)
        raw_score = self.fc(last_hidden).squeeze(1)  # (batch_size,)
        # Map (-inf, +inf) smoothly onto [1.0, 10.0]
        rating = 1.0 + 9.0 * torch.sigmoid(raw_score)
        return rating


if __name__ == "__main__":
    model = MovieRatingLSTM()
    dummy_batch = torch.randint(0, MAX_VOCAB_SIZE, (64, 250))
    preds = model(dummy_batch)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total trainable parameters: {total_params:,}")
    print(f"Output shape: {preds.shape}")
    print(f"Sample predicted ratings: {[round(v, 2) for v in preds[:8].tolist()]}")
