import math
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import EPOCHS, LEARNING_RATE, MODEL_PATH, SAVED_MODEL_DIR, SEED
from src.model import MovieRatingLSTM
from src.preprocess import get_dataloaders


def set_seed(seed: int = SEED) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        predictions = model(x_batch)
        loss = criterion(predictions, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_size = x_batch.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Return (MSE loss, RMSE, MAE) on the evaluation dataset."""
    model.eval()
    total_mse = 0.0
    total_mae = 0.0
    total_samples = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        predictions = model(x_batch)
        mse = criterion(predictions, y_batch)
        mae = torch.mean(torch.abs(predictions - y_batch))

        batch_size = x_batch.size(0)
        total_mse += mse.item() * batch_size
        total_mae += mae.item() * batch_size
        total_samples += batch_size

    avg_mse = total_mse / total_samples
    rmse = math.sqrt(avg_mse)
    avg_mae = total_mae / total_samples
    return avg_mse, rmse, avg_mae


def save_training_plot(history: Dict[str, List[float]]) -> None:
    epochs = range(1, len(history["train_rmse"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, history["train_rmse"], marker="o", label="Train RMSE")
    ax1.plot(epochs, history["val_rmse"], marker="s", label="Test RMSE")
    ax1.set_title("RMSE Across Epochs (1-10 Scale)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("RMSE (Stars)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["val_mae"], marker="^", color="darkorange", label="Test MAE")
    ax2.set_title("Test Mean Absolute Error (MAE)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MAE (Stars)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = SAVED_MODEL_DIR / "training_curves.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved training chart to: {plot_path}")


def main() -> None:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_loader, test_loader, _ = get_dataloaders()
    model = MovieRatingLSTM().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_rmse = float("inf")
    history: Dict[str, List[float]] = {"train_rmse": [], "val_rmse": [], "val_mae": []}

    for epoch in range(1, EPOCHS + 1):
        train_mse = train_one_epoch(model, train_loader, criterion, optimizer, device)
        train_rmse = math.sqrt(train_mse)
        _, val_rmse, val_mae = evaluate(model, test_loader, criterion, device)

        history["train_rmse"].append(train_rmse)
        history["val_rmse"].append(val_rmse)
        history["val_mae"].append(val_mae)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train RMSE: {train_rmse:.3f} | "
            f"Test RMSE: {val_rmse:.3f} | "
            f"Test MAE: {val_mae:.3f}"
        )

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  -> Saved new best weights to {MODEL_PATH}")

    save_training_plot(history)


if __name__ == "__main__":
    main()
