from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SAVED_MODEL_DIR = ROOT_DIR / "saved_model"
MODEL_PATH = SAVED_MODEL_DIR / "lstm_weights.pt"
VOCAB_PATH = SAVED_MODEL_DIR / "vocab.json"

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1

MAX_VOCAB_SIZE = 10000
MAX_SEQ_LEN = 250

EMBED_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 1
DROPOUT = 0.3

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 5
SEED = 42
