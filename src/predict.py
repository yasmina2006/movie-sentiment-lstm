import json
from typing import Dict, Tuple

import torch

from src.config import MODEL_PATH, VOCAB_PATH
from src.model import MovieRatingLSTM
from src.preprocess import encode_review


def load_artifacts(
    device: torch.device | None = None,
) -> Tuple[MovieRatingLSTM, Dict[str, int], torch.device]:
    """Load the saved vocabulary and trained LSTM weights for inference."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not VOCAB_PATH.exists():
        raise FileNotFoundError(f"Vocabulary file not found at {VOCAB_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model weights not found at {MODEL_PATH}. Run training first."
        )

    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab: Dict[str, int] = json.load(f)

    model = MovieRatingLSTM(vocab_size=len(vocab)).to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, vocab, device


def classify_rating(score: float) -> str:
    """Map a 1.0-10.0 predicted rating to a human-readable category."""
    if score >= 7.0:
        return "Positive"
    if score >= 4.5:
        return "Mixed / Average"
    return "Negative"


@torch.no_grad()
def predict_review(
    text: str,
    model: MovieRatingLSTM,
    vocab: Dict[str, int],
    device: torch.device,
) -> Tuple[float, str]:
    """Predict a 1.0-10.0 rating and sentiment label for a single raw movie review."""
    token_ids = encode_review(text, vocab)
    input_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
    raw_pred = model(input_tensor).item()
    rating = round(float(raw_pred), 1)
    return rating, classify_rating(rating)
