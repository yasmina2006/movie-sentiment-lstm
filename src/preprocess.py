import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, Dataset

from src.config import (
    BATCH_SIZE,
    MAX_SEQ_LEN,
    MAX_VOCAB_SIZE,
    PAD_IDX,
    PAD_TOKEN,
    ROOT_DIR,
    SAVED_MODEL_DIR,
    SEED,
    UNK_IDX,
    UNK_TOKEN,
    VOCAB_PATH,
)

REPO_ID = "Nouse2005khaniya/IMDB-Reviews"
DATA_DIR = ROOT_DIR / "data" / "imdb_reviews"


def download_and_load_reviews() -> Tuple[List[str], List[float]]:
    """Download all JSON movie review files from Hugging Face and extract (review, rating) pairs."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    local_dir = Path(
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            allow_patterns="*.json",
            local_dir=str(DATA_DIR),
        )
    )

    texts: List[str] = []
    ratings: List[float] = []

    for json_file in sorted(local_dir.rglob("*.json")):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("reviews", []) if isinstance(data, dict) else data
        if not isinstance(items, list):
            continue
        for entry in items:
            review_text = str(entry.get("review", "")).strip()
            raw_rating = entry.get("rating")
            if review_text and raw_rating is not None:
                try:
                    rating_val = float(raw_rating)
                    if 1.0 <= rating_val <= 10.0:
                        texts.append(review_text)
                        ratings.append(rating_val)
                except ValueError:
                    continue

    return texts, ratings


def clean_and_tokenize(text: str) -> List[str]:
    """Lowercase text, strip HTML tags, remove punctuation, and split into words."""
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.split()


def build_vocab(texts: List[str], max_size: int = MAX_VOCAB_SIZE) -> Dict[str, int]:
    """Build a word-to-index dictionary from the most frequent training tokens."""
    counter: Counter = Counter()
    for text in texts:
        counter.update(clean_and_tokenize(text))

    vocab: Dict[str, int] = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for word, _ in counter.most_common(max_size - len(vocab)):
        vocab[word] = len(vocab)
    return vocab


def encode_review(text: str, vocab: Dict[str, int], max_len: int = MAX_SEQ_LEN) -> List[int]:
    """Convert raw review text into a fixed-length list of token IDs."""
    tokens = clean_and_tokenize(text)
    ids = [vocab.get(token, UNK_IDX) for token in tokens[:max_len]]
    if len(ids) < max_len:
        ids.extend([PAD_IDX] * (max_len - len(ids)))
    return ids


class IMDbRatingDataset(Dataset):
    """PyTorch Dataset wrapping encoded movie reviews and 1-10 numerical ratings."""

    def __init__(self, texts: List[str], ratings: List[float], vocab: Dict[str, int]):
        self.encoded_reviews = [encode_review(text, vocab) for text in texts]
        self.ratings = ratings

    def __len__(self) -> int:
        return len(self.ratings)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(self.encoded_reviews[idx], dtype=torch.long)
        y = torch.tensor(self.ratings[idx], dtype=torch.float32)
        return x, y


def get_dataloaders(
    batch_size: int = BATCH_SIZE,
) -> Tuple[DataLoader, DataLoader, Dict[str, int]]:
    """Download Nouse2005khaniya/IMDB-Reviews, split 80/20, build vocab, and return DataLoaders."""
    texts, ratings = download_and_load_reviews()

    # Deterministic 80/20 train/test split
    combined = list(zip(texts, ratings))
    rng = random.Random(SEED)
    rng.shuffle(combined)
    split_idx = int(0.8 * len(combined))

    train_pairs = combined[:split_idx]
    test_pairs = combined[split_idx:]

    train_texts, train_ratings = zip(*train_pairs)
    test_texts, test_ratings = zip(*test_pairs)

    vocab = build_vocab(list(train_texts))
    SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    train_dataset = IMDbRatingDataset(list(train_texts), list(train_ratings), vocab)
    test_dataset = IMDbRatingDataset(list(test_texts), list(test_ratings), vocab)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, vocab


if __name__ == "__main__":
    train_loader, test_loader, vocab = get_dataloaders()
    sample_x, sample_y = next(iter(train_loader))
    print(f"Total train samples: {len(train_loader.dataset)} | Test samples: {len(test_loader.dataset)}")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Batch input shape: {sample_x.shape}")
    print(f"Sample 1-10 ratings in batch: {sample_y[:10].tolist()}")
