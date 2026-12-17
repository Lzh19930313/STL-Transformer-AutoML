"""Direct multi-step forecasting for a single monthly time series."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


TRAIN_START = "2010-01-01"
TEST_START = "2024-01-01"
TEST_END = "2025-05-01"
SEQ_LENGTH = 12
HORIZON = len(pd.date_range(TEST_START, TEST_END, freq="MS"))
SEED = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data(file_path):
    """For STL inputs, fit the decomposition on the training period only."""
    df = pd.read_csv(file_path)
    df["date"] = pd.to_datetime(dict(year=df.year, month=df.month, day=1))
    series = df.set_index("date").sort_index().loc[TRAIN_START:TEST_END, "water_level"]
    if series.index.has_duplicates:
        raise ValueError("Duplicate months found in the input data.")

    dates = pd.date_range(TRAIN_START, TEST_END, freq="MS")
    train_dates = dates[:-HORIZON]
    if not train_dates.isin(series.index).all():
        raise ValueError("One or more training months are missing.")

    train = pd.to_numeric(series.loc[train_dates]).astype(float)
    train = train.interpolate(method="linear", limit_area="inside")
    if not np.isfinite(train).all():
        raise ValueError("Training data contain nonfinite values or missing endpoints.")

    truth = pd.to_numeric(series.reindex(dates[-HORIZON:])).astype(float)
    return train, truth


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(1))

    def forward(self, x):
        return x + self.pe[:x.size(0)]


class WaterLevelTransformer(nn.Module):
    def __init__(
        self, input_dim, d_model, nhead, num_layers, dropout=0.1, horizon=HORIZON
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=512,
            dropout=dropout,
            batch_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers)
        self.decoder = nn.Linear(d_model, horizon)

    def forward(self, src):
        src = self.embedding(src) * np.sqrt(self.d_model)
        output = self.transformer_encoder(self.pos_encoder(src))
        return self.decoder(output[-1])


def prepare_data(train, seq_length=SEQ_LENGTH, horizon=HORIZON):
    if min(seq_length, horizon) < 1 or len(train) < seq_length + horizon:
        raise ValueError("Check the training length, input window and forecast horizon.")

    scaler = StandardScaler()
    z = scaler.fit_transform(train.to_numpy().reshape(-1, 1)).ravel()
    windows = np.lib.stride_tricks.sliding_window_view(z, seq_length + horizon).copy()
    x = torch.tensor(windows[:, :seq_length], dtype=torch.float32).T.unsqueeze(-1)
    y = torch.tensor(windows[:, seq_length:], dtype=torch.float32)
    future = torch.tensor(z[-seq_length:], dtype=torch.float32).reshape(seq_length, 1, 1)
    return x, y, future, scaler


def train_model(model, X_train, y_train, epochs, batch_size, lr=0.01):
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    dataset = TensorDataset(X_train.transpose(0, 1), y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    losses = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x = batch_x.transpose(0, 1).to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        losses.append(epoch_loss / len(loader))
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {losses[-1]:.6f}")

    return losses

@torch.no_grad()
def predict(model, x, scaler):
    model.eval()
    z = model(x.to(device)).cpu().numpy()
    return scaler.inverse_transform(z.reshape(-1, 1)).reshape(z.shape)


def metrics(label, actual, pred):
    mask = np.isfinite(actual)
    if not mask.any():
        print(f"{label}: No observations available for evaluation.")
        return

    a, b = actual[mask], pred[mask]
    errors = a - b
    rmse = np.sqrt(np.mean(errors**2))
    mae = np.abs(errors).mean()
    r2 = 1 - np.sum(errors**2) / np.sum((a - a.mean())**2) if np.ptp(a) > 0 else np.nan
    print(f"{label} n={len(a)} RMSE={rmse:.5f} MAE={mae:.5f} R^2={r2:.5f}")

def main():
    cli = argparse.ArgumentParser(description="Direct multi-step Transformer forecasting")
    cli.add_argument("--input", default="resid.csv", help="CSV columns: year, month, water_level")
    cli.add_argument("--epochs", type=int, default=3000)
    cli.add_argument("--d-model", type=int, default=128)
    cli.add_argument("--output", default="direct_results")
    args = cli.parse_args()
    if args.epochs < 1 or args.d_model < 4 or args.d_model % 4:
        cli.error("--epochs must be positive and --d-model must be a positive multiple of 4.")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"Using device: {device}")
    train, truth = load_data(args.input)
    x, y, future, scaler = prepare_data(train)
    print(f"Training months: {len(train)}, training windows: {len(y)}, horizon: {HORIZON}")
    print(f"Training mean: {scaler.mean_[0]:.8f}, standard deviation: {np.sqrt(scaler.var_[0]):.8f}")

    model = WaterLevelTransformer(1, args.d_model, 4, 2)
    losses = train_model(model, x, y, epochs=args.epochs, batch_size=32, lr=0.0001)
    forecast = predict(model, future, scaler)[0]

    # Average overlapping in-sample fits for each training month.
    fitted = predict(model, x, scaler)
    pos = (np.arange(len(y))[:, None] + np.arange(HORIZON)).ravel()
    fit = np.bincount(pos, weights=fitted.ravel()) / np.bincount(pos)
    obs = train.iloc[SEQ_LENGTH:]
    metrics("Training fit", obs.to_numpy(), fit)
    metrics("Test forecast", truth.to_numpy(), forecast)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{Path(args.input).stem}_d{args.d_model}_{truth.index[0]:%Y%m}_{truth.index[-1]:%Y%m}"
    result = pd.DataFrame({
        "date": obs.index.append(truth.index),
        "actual": np.r_[obs.values, truth.values],
        "predicted": np.r_[fit, forecast],
        "stage": ["train_fit"] * len(obs) + ["test"] * len(truth),
    })
    path = out / (prefix + ".csv")
    result.to_csv(path, index=False, encoding="utf-8-sig")
    print(path.resolve())

    fig, axes = plt.subplots(3, 1, figsize=(13, 10))
    for ax, series, estimate, label in [
        (axes[0], obs, fit, "Training fit"),
        (axes[1], truth, forecast, "Direct multi-step forecast"),
    ]:
        ax.plot(series.index, series.values, label="Observed")
        ax.plot(series.index, estimate, label=label)
        ax.legend()
        ax.grid(alpha=0.3)
    axes[2].plot(losses)
    axes[2].set_title("Training loss (MSE)")
    fig.tight_layout()
    fig.savefig(out / (prefix + ".png"), dpi=180)
    plt.show()

if __name__ == "__main__":
    main()
