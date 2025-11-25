import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------------------- 1. Hyperparameters ----------------------------
L = 48  # look-back window length
n = 7  # forecast horizon (prediction steps)
d_model = 128  # model dimension
nhead = 2  # number of attention heads
num_layers = 1  # number of transformer layers
batch_size = 64
epochs = 1000
lr = 1e-4  # learning rate
device = 'cuda' if torch.cuda.is_available() else 'cpu'
data_path = os.path.expanduser("~/Desktop/xxxx")

# Test-time training (TTT) hyperparameters
ttt_lambda = 0.1  # weight for reconstruction loss
ttt_lr = 1e-5  # learning rate for TTT adaptation
ttt_steps = 2  # number of TTT gradient steps
mask_ratio = 0.3  # masking ratio for reconstruction

torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
# ---------------------------- 2. Data loading ----------------------------
df = pd.read_csv(data_path, encoding='gbk')

# Split features and targets
feature_cols = [c for i, c in enumerate(df.columns) if i not in [0, 1, 2, 3]]
label_cols = df.columns[1:4].tolist()

X_all = df[feature_cols].values.astype(np.float32)
y_all = df[label_cols].values.astype(np.float32)

# Normalization
x_scaler = StandardScaler().fit(X_all)
y_scaler = StandardScaler().fit(y_all)
X_all = x_scaler.transform(X_all)
y_all = y_scaler.transform(y_all)


# ---------------------------- 3. Dataset Construction ----------------------------
class BlastDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X) - L - n + 1

    def __getitem__(self, idx):
        x = self.X[idx:idx + L]  # (L, D)
        y = self.y[idx + L - 1:idx + L - 1 + n]  # (n, 3)
        return x, y


full_ds = BlastDataset(X_all, y_all)

# Split dataset chronologically
total_len = len(full_ds)
train_len = int(0.8 * total_len)
valid_len = int(0.1 * total_len)
test_len = total_len - train_len - valid_len

train_ds = torch.utils.data.Subset(full_ds, list(range(0, train_len)))
valid_ds = torch.utils.data.Subset(full_ds, list(range(train_len, train_len + valid_len)))
test_ds = torch.utils.data.Subset(full_ds, list(range(train_len + valid_len, total_len)))

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, drop_last=True)
valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, drop_last=False)
test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False)


# ---------------------------- 4. Functions ----------------------------
def apply_random_masking(x, mask_ratio):
    """
    Args:
        x: (B, L, D)
        mask_ratio:
    Returns:
        x_masked:
        mask_positions:
    """
    B, L, D = x.shape
    device = x.device
    mask_positions = torch.rand(B, L, D, device=device) < mask_ratio
    x_masked = x.clone()
    x_masked[mask_positions] = 0.0
    return x_masked, mask_positions

def masked_mse_loss(pred, target, mask_positions):
    """
    Args:
        pred: (B, L, D)
        target: (B, L, D)
        mask_positions: (B, L, D)
    Returns:
        loss
    """

    diff = (pred - target) ** 2
    if mask_positions.sum() == 0:
        return diff.mean() * 0.0
    masked_diff = diff[mask_positions]
    return masked_diff.mean()


def test_time_training(model, x_test, steps, lr, mask_ratio):
    """
    Args:
        model:
        x_test: (B, L, D)
        steps: TTT
        lr: TTT
    """

    original_training = model.training
    model.train()

    # Freeze decoder, train encoder and reconstruction head
    trainable_params = []
    for name, param in model.named_parameters():
        if 'decoder' in name or 'output_proj' in name:
            param.requires_grad = False
        else:
            param.requires_grad = True
            trainable_params.append(param)

    if not trainable_params:
        print("Warning: No trainable parameters found for TTT")
        return

    # TTT optimize
    ttt_optimizer = torch.optim.Adam(trainable_params, lr=lr)
    for step in range(steps):
        try:

            x_masked, mask_positions = apply_random_masking(x_test, mask_ratio)
            x_reconstructed = model(x_masked, mode='reconstruction')
            recon_loss = masked_mse_loss(x_reconstructed, x_test, mask_positions)

            if not recon_loss.requires_grad:
                print(f"Warning: TTT step {step + 1}, loss does not require grad, skipping")
                continue
            ttt_optimizer.zero_grad()
            recon_loss.backward()
            ttt_optimizer.step()

        except RuntimeError as e:
            print(f"Warning: TTT step {step + 1} failed: {e}")
            print("Continuing with remaining steps...")
            continue

    for param in model.parameters():
        param.requires_grad = True
    model.train(original_training)


# ---------------------------- 5. Transformer  ----------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerAR(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_layers, pred_len, mask_ratio, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.mask_ratio = mask_ratio
        self.dropout = nn.Dropout(dropout)
        self.dropout_rate = dropout
        self.input_proj = nn.Linear(input_dim, d_model)
        self.quality_embed = nn.Linear(3, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        self.start_token = nn.Parameter(torch.randn(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model, dropout=dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.output_proj = nn.Linear(d_model, 3)

        self.reconstruction_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, input_dim)
        )

    def generate_square_subsequent_mask(self, sz, device):
        mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask

    def forward(self, x_enc, mode="prediction"):
        B, L, _ = x_enc.shape
        device = x_enc.device

        # encoder
        enc_embedding = self.input_proj(x_enc)
        enc_in = self.pos_enc(enc_embedding)
        memory = self.encoder(enc_in)  # (B, L, d_model)

        # Mode-dependent output
        if mode == "reconstruction":
            reconstructed = self.reconstruction_head(memory)
            return reconstructed  # (B, L, input_dim)

        elif mode == "prediction":
            # Decoder input tokens
            # tgt = enc_embedding[:, -1:, :]  # (B, 1, d_model)
            # tgt = memory[:, -1:, :]
            tgt = self.start_token.expand(B, -1, -1)  # (B, 1, d_model)
            outputs = []

            for step in range(self.pred_len):
                seq_len = tgt.size(1)
                mask = self.generate_square_subsequent_mask(
                    seq_len, device )  # (seq_len, seq_len)
                tgt_pos = self.pos_enc(tgt)
                dec_out = self.decoder(tgt_pos, memory, tgt_mask=mask  )  # (B, seq_len, d_model)

                next_token = self.output_proj(dec_out[:, -1:, :])  # (B, 1, 3)
                outputs.append(next_token)

                if step < self.pred_len - 1:
                    next_embed = self.quality_embed(next_token)
                    tgt = torch.cat([tgt, next_embed], dim=1)

            return torch.cat(outputs, dim=1)  # (B, n, 3)

        else:
            raise ValueError(f"Unsupported mode: {mode}. Supported modes: 'reconstruction', 'prediction'")


model = TransformerAR(input_dim=X_all.shape[1], d_model=d_model,
                      nhead=nhead, num_layers=num_layers, pred_len=n, mask_ratio=mask_ratio,dropout=0.1).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)


class WeightedMSELoss(nn.Module):
    def __init__(self, weights, device=device):
        super().__init__()
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32, device=device))

    def forward(self, pred, target):
        # pred/target: (B, n, 3)
        se = (pred - target) ** 2  # (B, n, 3)
        mse_per_step = se.mean(dim=-1)  # (B, n)
        weighted = mse_per_step * self.weights  # (B, n)
        return weighted.mean()

loss_weights = [0.4, 0.25, 0.15, 0.1, 0.05, 0.03, 0.02]
loss_fn = WeightedMSELoss(loss_weights, device=device)

# ---------------------------- 6.Training and Validation ----------------------------
train_losses, val_losses = [], []
for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0
    pred_loss_total = 0
    recon_loss_total = 0

    for xb, yb in tqdm(train_loader, desc=f"Epoch {epoch}"):
        xb, yb = xb.to(device), yb.to(device)

        # prediction
        pred = model(xb, mode='prediction')
        pred_loss = loss_fn(pred, yb)

        # reconstruction
        x_masked, mask_positions = apply_random_masking(xb, mask_ratio)
        x_reconstructed = model(x_masked, mode='reconstruction')
        recon_loss = masked_mse_loss(x_reconstructed, xb, mask_positions)

        # total loss
        total_loss = pred_loss + ttt_lambda * recon_loss
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        train_loss += total_loss.item() * xb.size(0)
        pred_loss_total += pred_loss.item() * xb.size(0)
        recon_loss_total += recon_loss.item() * xb.size(0)

    train_loss /= len(train_loader.dataset)
    pred_loss_total /= len(train_loader.dataset)
    recon_loss_total /= len(train_loader.dataset)
    train_losses.append(train_loss)


    model.eval()
    valid_loss = 0
    valid_pred_loss_total = 0
    valid_recon_loss_total = 0

    with torch.no_grad():
        for xb, yb in valid_loader:
            xb, yb = xb.to(device), yb.to(device)

            pred = model(xb, mode='prediction')
            pred_loss = loss_fn(pred, yb)
            x_masked, mask_positions = apply_random_masking(xb, mask_ratio)
            x_reconstructed = model(x_masked, mode='reconstruction')
            recon_loss = masked_mse_loss(x_reconstructed, xb, mask_positions)
            total_loss = pred_loss + ttt_lambda * recon_loss
            valid_loss += total_loss.item() * xb.size(0)
            valid_pred_loss_total += pred_loss.item() * xb.size(0)
            valid_recon_loss_total += recon_loss.item() * xb.size(0)

    valid_loss /= len(valid_loader.dataset)
    valid_pred_loss_total /= len(valid_loader.dataset)
    valid_recon_loss_total /= len(valid_loader.dataset)
    val_losses.append(valid_loss)

    print(f"Epoch {epoch}: train={train_loss:.4f} (pred={pred_loss_total:.4f}, recon={recon_loss_total:.4f}), "
          f"valid={valid_loss:.4f} (pred={valid_pred_loss_total:.4f}, recon={valid_recon_loss_total:.4f})")

# ---------------------------- 7. Testing ----------------------------
model.eval()
all_predictions = []
all_targets = []
desc = "Testing with TTT" if ttt_steps > 0 else "Testing (No TTT)"
for i, (xb, yb) in enumerate(tqdm(test_loader, desc=desc)):
    xb, yb = xb.to(device), yb.to(device)

    if ttt_steps > 0:
        test_time_training(model, xb, steps=ttt_steps, lr=ttt_lr, mask_ratio=mask_ratio)

    with torch.no_grad():
        pred = model(xb, mode='prediction')

    # Inverse normalization
    pred_np = y_scaler.inverse_transform(
        pred.cpu().numpy().reshape(-1, 3)).reshape(-1, n, 3)
    true_np = y_scaler.inverse_transform(
        yb.cpu().numpy().reshape(-1, 3)).reshape(-1, n, 3)
    all_predictions.append(pred_np)
    all_targets.append(true_np)


all_predictions = np.concatenate(all_predictions, axis=0)
all_targets = np.concatenate(all_targets, axis=0)
mse = mean_squared_error(all_targets.flatten(), all_predictions.flatten())
mae = mean_absolute_error(all_targets.flatten(), all_predictions.flatten())
r2 = r2_score(all_targets.flatten(), all_predictions.flatten())

print(f"MSE: {mse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R²: {r2:.4f}")