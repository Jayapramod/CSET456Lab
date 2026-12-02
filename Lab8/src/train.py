import os
import glob
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import joblib


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42

LOOKBACK = 14
PATCH_LENGTH = 4
STRIDE = 2

D_MODEL = 64
NUM_HEADS = 4
NUM_LAYERS = 3
DROPOUT = 0.2

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.0005

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"

DEVICE = torch.device("cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Device:", DEVICE)


# ==========================================
# 2. LOAD DATASET
# ==========================================

csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))

if not csv_files:
    raise FileNotFoundError(
        "No CSV dataset found inside the data folder!"
    )

DATA_PATH = csv_files[0]

print("\nLoading dataset:", DATA_PATH)

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())


# ==========================================
# 3. DATA CLEANING
# ==========================================

df.columns = df.columns.str.strip()

df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

df = df.dropna(
    subset=["Date", "RainTomorrow"]
).copy()

# Normalize target labels

df["RainTomorrow"] = (
    df["RainTomorrow"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df = df[
    df["RainTomorrow"].isin(["yes", "no"])
].copy()

df["RainTomorrow"] = (
    df["RainTomorrow"] == "yes"
).astype(int)

# Sort chronologically within locations

df = df.sort_values(
    ["Location", "Date"]
).reset_index(drop=True)


# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================

# Extract useful date information

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfYear"] = df["Date"].dt.dayofyear
df["DayOfWeek"] = df["Date"].dt.dayofweek

# Cyclical date encoding

df["MonthSin"] = np.sin(
    2 * np.pi * df["Month"] / 12
)

df["MonthCos"] = np.cos(
    2 * np.pi * df["Month"] / 12
)

df["DaySin"] = np.sin(
    2 * np.pi * df["DayOfYear"] / 365.25
)

df["DayCos"] = np.cos(
    2 * np.pi * df["DayOfYear"] / 365.25
)


# ==========================================
# 5. REMOVE DATA LEAKAGE
# ==========================================

# RISK_MM contains tomorrow's rainfall.
# It must NOT be used as an input feature.

df = df.drop(
    columns=["RISK_MM", "RainTomorrow", "Date"],
    errors="ignore"
)

# Keep Location for grouping sequences,
# but do not use it as an input feature.

locations = df["Location"].copy()

df = df.drop(
    columns=["Location"],
    errors="ignore"
)


# ==========================================
# 6. HANDLE MISSING VALUES
# ==========================================

# Chronological 80:20 split boundary

original_dates = pd.to_datetime(
    pd.read_csv(DATA_PATH)["Date"],
    errors="coerce"
)

# Use the cleaned dataset's date information
# retained separately before feature extraction.

# Reconstruct the cleaned date index from the
# original dataframe's corresponding rows.

# We retain dates and labels from the original
# cleaned dataset for sequence construction.

# Reload clean date and target information.

raw = pd.read_csv(DATA_PATH)
raw.columns = raw.columns.str.strip()
raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
raw["RainTomorrow"] = (
    raw["RainTomorrow"].astype(str).str.strip().str.lower()
)

raw = raw[
    raw["Date"].notna()
    & raw["RainTomorrow"].isin(["yes", "no"])
].copy()

raw["RainTomorrow"] = (
    raw["RainTomorrow"] == "yes"
).astype(int)

raw = raw.sort_values(
    ["Location", "Date"]
).reset_index(drop=True)

# Align features with the clean chronological dataset

dates = raw["Date"].copy()
labels = raw["RainTomorrow"].copy()
locations = raw["Location"].copy()

# Calculate chronological split boundary

unique_dates = np.sort(dates.unique())

split_position = int(len(unique_dates) * 0.8)

split_date = unique_dates[split_position]

print("\nTraining cutoff:", split_date)


# ==========================================
# 7. ENCODE CATEGORICAL FEATURES
# ==========================================

# Identify categorical columns

categorical_columns = df.select_dtypes(
    include=["object"]
).columns.tolist()

# Fill categorical missing values

for col in categorical_columns:
    df[col] = df[col].fillna("Unknown").astype(str)

# One-hot encoding

df = pd.get_dummies(
    df,
    columns=categorical_columns,
    dtype=np.float32
)

# Convert all features to numeric

df = df.apply(
    pd.to_numeric,
    errors="coerce"
)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

# Calculate medians using training-period rows only

train_row_mask = (
    dates.reset_index(drop=True) <= split_date
)

medians = df.loc[train_row_mask].median()

df = df.fillna(medians).fillna(0)

# Normalize features

scaler = StandardScaler()

scaler.fit(
    df.loc[train_row_mask]
)

features = scaler.transform(df)

features = features.astype(np.float32)

print("\nTotal Input Features:", features.shape[1])


# ==========================================
# 8. GENERATE SEQUENTIAL DATA
# ==========================================

class WeatherDataset(Dataset):

    def __init__(self, X, y):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):

        return self.X[index], self.y[index]


def create_sequences(
    features,
    labels,
    locations,
    dates,
    lookback
):

    X = []
    y = []
    sequence_dates = []

    # Group data by location

    grouped = locations.groupby(
        locations
    ).groups

    for location, indices in grouped.items():

        indices = np.array(
            list(indices)
        )

        # Already sorted chronologically

        for i in range(
            lookback - 1,
            len(indices)
        ):

            window_indices = indices[
                i - lookback + 1:i + 1
            ]

            target_index = indices[i]

            sequence = features[
                window_indices
            ]

            target = labels.iloc[
                target_index
            ]

            target_date = dates.iloc[
                target_index
            ]

            X.append(sequence)
            y.append(target)
            sequence_dates.append(target_date)

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32),
        np.array(sequence_dates)
    )


X, y, sequence_dates = create_sequences(
    features,
    labels.reset_index(drop=True),
    locations.reset_index(drop=True),
    dates.reset_index(drop=True),
    LOOKBACK
)

print("\nSequence Shape:", X.shape)
print("Labels Shape:", y.shape)


# ==========================================
# 9. TRAIN / TEST SPLIT
# ==========================================

train_mask = sequence_dates <= split_date
test_mask = sequence_dates > split_date

X_train = X[train_mask]
y_train = y[train_mask]

X_test = X[test_mask]
y_test = y[test_mask]

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

if len(X_train) == 0 or len(X_test) == 0:
    raise ValueError(
        "Training or testing dataset is empty. "
        "Check your dataset and date distribution."
    )


# ==========================================
# 10. CREATE DATALOADERS
# ==========================================

train_dataset = WeatherDataset(
    X_train,
    y_train
)

test_dataset = WeatherDataset(
    X_test,
    y_test
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# 11. PATCHTST MODEL
# ==========================================

class PatchTST(nn.Module):

    def __init__(
        self,
        num_features,
        seq_len=14,
        patch_len=4,
        stride=2,
        d_model=64,
        n_heads=4,
        n_layers=3,
        dropout=0.2
    ):

        super(PatchTST, self).__init__()

        self.num_features = num_features

        self.patch_len = patch_len

        self.stride = stride

        # Calculate number of patches

        self.num_patches = (
            (seq_len - patch_len) // stride
        ) + 1

        # Patch embedding

        self.patch_embedding = nn.Linear(
            patch_len,
            d_model
        )

        # Positional embedding

        self.positional_embedding = nn.Parameter(
            torch.randn(
                1,
                self.num_patches,
                d_model
            ) * 0.02
        )

        # Transformer encoder

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers
        )

        self.norm = nn.LayerNorm(d_model)

        # Classification head

        self.classifier = nn.Sequential(

            nn.Linear(
                self.num_patches * d_model,
                64
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                64,
                1
            )
        )

    def forward(self, x):

        # Input:
        # [Batch, Sequence Length, Features]

        batch_size = x.shape[0]

        # Channel-independent processing

        x = x.transpose(1, 2)

        # [Batch, Features, Sequence Length]

        # Create patches

        x = x.unfold(
            dimension=-1,
            size=self.patch_len,
            step=self.stride
        )

        # [Batch, Features, Patches, Patch Length]

        # Flatten batch and feature dimensions

        x = x.reshape(
            batch_size * self.num_features,
            self.num_patches,
            self.patch_len
        )

        # Patch embedding

        x = self.patch_embedding(x)

        # Add positional information

        x = x + self.positional_embedding

        # Transformer

        x = self.transformer_encoder(x)

        x = self.norm(x)

        # Flatten patch representations

        x = x.reshape(
            batch_size * self.num_features,
            -1
        )

        # Classification

        x = self.classifier(x)

        # Restore batch and feature dimensions

        x = x.reshape(
            batch_size,
            self.num_features
        )

        # Aggregate feature predictions

        x = x.mean(dim=1)

        return x


# ==========================================
# 12. INITIALIZE MODEL
# ==========================================

num_features = X_train.shape[2]

model = PatchTST(
    num_features=num_features,
    seq_len=LOOKBACK,
    patch_len=PATCH_LENGTH,
    stride=STRIDE,
    d_model=D_MODEL,
    n_heads=NUM_HEADS,
    n_layers=NUM_LAYERS,
    dropout=DROPOUT
).to(DEVICE)

print("\n================================")
print("PATCHTST MODEL")
print("================================")

print(model)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nTrainable Parameters:", total_parameters)


# ==========================================
# 13. LOSS AND OPTIMIZER
# ==========================================

positive_count = max(
    np.sum(y_train == 1),
    1
)

negative_count = np.sum(y_train == 0)

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32
).to(DEVICE)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)


# ==========================================
# 14. TRAINING LOOP
# ==========================================

train_losses = []

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(DEVICE)
        batch_y = batch_y.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(batch_X).squeeze(-1)

        loss = criterion(
            outputs,
            batch_y
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    train_losses.append(epoch_loss)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {epoch_loss:.4f}"
    )


# ==========================================
# 15. MODEL EVALUATION
# ==========================================

model.eval()

predictions = []
actuals = []

with torch.no_grad():

    for batch_X, batch_y in test_loader:

        batch_X = batch_X.to(DEVICE)

        outputs = model(batch_X).squeeze(-1)

        probabilities = torch.sigmoid(outputs)

        predicted = (
            probabilities >= 0.5
        ).int()

        predictions.extend(
            predicted.cpu().numpy()
        )

        actuals.extend(
            batch_y.numpy()
        )

predictions = np.array(predictions)
actuals = np.array(actuals).astype(int)


# ==========================================
# 16. PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(
    actuals,
    predictions
)

precision = precision_score(
    actuals,
    predictions,
    zero_division=0
)

recall = recall_score(
    actuals,
    predictions,
    zero_division=0
)

f1 = f1_score(
    actuals,
    predictions,
    zero_division=0
)

print("\n================================")
print("PATCHTST PERFORMANCE")
print("================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        actuals,
        predictions,
        target_names=["No Rain", "Rain"],
        zero_division=0
    )
)


# ==========================================
# 17. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    actuals,
    predictions
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Rain", "Rain"],
    yticklabels=["No Rain", "Rain"]
)

plt.title("PatchTST Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/confusion_matrix.png"
)

plt.show()


# ==========================================
# 18. TRAINING LOSS GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    train_losses,
    label="Training Loss"
)

plt.title("PatchTST Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid()

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/training_loss.png"
)

plt.show()


# ==========================================
# 19. SAVE MODEL
# ==========================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "num_features": num_features,
        "lookback": LOOKBACK,
        "patch_length": PATCH_LENGTH,
        "stride": STRIDE,
        "d_model": D_MODEL,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS
    },
    f"{MODEL_DIR}/patchtst_weather.pth"
)

joblib.dump(
    scaler,
    f"{MODEL_DIR}/weather_scaler.pkl"
)

print("\n================================")
print("TRAINING COMPLETED")
print("================================")

print("Model saved in models/")
print("Graphs saved in outputs/")