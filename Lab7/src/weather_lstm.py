import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import joblib

# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
SEQUENCE_LENGTH = 7
EPOCHS = 30
BATCH_SIZE = 64

np.random.seed(SEED)
tf.random.set_seed(SEED)

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

csv_files = glob.glob("data/*.csv")

if not csv_files:
    raise FileNotFoundError("No CSV file found inside the data folder!")

DATA_PATH = csv_files[0]

print("Loading dataset:", DATA_PATH)

df = pd.read_csv(DATA_PATH)

print("\nDataset Shape:", df.shape)
print("\nDataset Columns:")
print(df.columns.tolist())

# ==========================================
# 3. DATA CLEANING
# ==========================================

# Remove unnecessary spaces from column names
df.columns = df.columns.str.strip()

# Convert date column
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Remove rows without valid date or target
df = df.dropna(subset=["Date", "RainTomorrow"])

# Convert target into binary values
df["RainTomorrow"] = (
    df["RainTomorrow"]
    .astype(str)
    .str.strip()
    .map({"No": 0, "Yes": 1})
)

df = df.dropna(subset=["RainTomorrow"])
df["RainTomorrow"] = df["RainTomorrow"].astype(int)

# Sort observations by location and date
df = df.sort_values(["Location", "Date"]).reset_index(drop=True)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Distribution:")
print(df["RainTomorrow"].value_counts())

# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================

# Extract useful information from date
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfYear"] = df["Date"].dt.dayofyear

# Columns not used as input features
# RISK_MM is excluded to prevent data leakage.
excluded_columns = [
    "Date",
    "RainTomorrow",
    "RISK_MM"
]

feature_columns = [
    col for col in df.columns
    if col not in excluded_columns
]

# Identify categorical and numerical columns
categorical_columns = df[feature_columns].select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_columns = [
    col for col in feature_columns
    if col not in categorical_columns
]

print("\nNumerical Features:", numerical_columns)
print("\nCategorical Features:", categorical_columns)

# ==========================================
# 5. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

# Use the earliest 80% of dates for training
unique_dates = np.sort(df["Date"].unique())

split_index = int(len(unique_dates) * 0.80)
split_index = min(max(split_index, 1), len(unique_dates) - 1)

split_date = pd.Timestamp(unique_dates[split_index])

print("\nTraining cutoff date:", split_date)

train_rows = df["Date"] < split_date

# ==========================================
# 6. DATA PREPROCESSING
# ==========================================

# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# Fit only on training observations
X_train_rows = preprocessor.fit_transform(
    df.loc[train_rows, feature_columns]
)

# Transform all observations
X_all = preprocessor.transform(df[feature_columns])

# Convert sparse matrix if necessary
if hasattr(X_all, "toarray"):
    X_all = X_all.toarray()

X_all = X_all.astype(np.float32)

y_all = df["RainTomorrow"].values
dates = df["Date"].values
locations = df["Location"].values

print("\nPreprocessed Data Shape:", X_all.shape)

# ==========================================
# 7. CREATE SEQUENTIAL DATA FOR LSTM
# ==========================================

X_sequences = []
y_sequences = []
sequence_dates = []

# Create sequences separately for each location
for location in df["Location"].unique():

    indices = np.where(locations == location)[0]

    # Already sorted by date
    location_X = X_all[indices]
    location_y = y_all[indices]
    location_dates = dates[indices]

    for i in range(SEQUENCE_LENGTH, len(indices)):

        # Previous 7 days as input
        sequence = location_X[
            i - SEQUENCE_LENGTH:i
        ]

        # Target is the following day's classification
        target = location_y[i]

        X_sequences.append(sequence)
        y_sequences.append(target)
        sequence_dates.append(location_dates[i])

X = np.array(X_sequences, dtype=np.float32)
y = np.array(y_sequences, dtype=np.int32)
sequence_dates = np.array(sequence_dates)

print("\nLSTM Sequence Shape:", X.shape)
print("Target Shape:", y.shape)

# ==========================================
# 8. TRAIN-TEST SEPARATION
# ==========================================

train_mask = sequence_dates < np.datetime64(split_date)

test_mask = ~train_mask

X_train = X[train_mask]
X_test = X[test_mask]

y_train = y[train_mask]
y_test = y[test_mask]

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

if len(X_train) == 0 or len(X_test) == 0:
    raise ValueError("Insufficient training or testing sequences.")

if len(np.unique(y_train)) < 2:
    raise ValueError("Training data must contain both Rain and No Rain classes.")

print("\nTraining Target Distribution:")
print(pd.Series(y_train).value_counts())

# ==========================================
# 9. HANDLE CLASS IMBALANCE
# ==========================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, weights)
}

print("\nClass Weights:", class_weights)

# ==========================================
# 10. BUILD LSTM MODEL
# ==========================================

number_of_features = X_train.shape[2]

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(SEQUENCE_LENGTH, number_of_features)
    ),

    tf.keras.layers.LSTM(
        64,
        return_sequences=True
    ),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.LSTM(
        32,
        return_sequences=False
    ),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(
        16,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )

])

# ==========================================
# 11. COMPILE MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

print("\nMODEL SUMMARY")
model.summary()

# ==========================================
# 12. CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "models/best_weather_lstm.keras",
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001
    )

]

# ==========================================
# 13. TRAIN MODEL
# ==========================================

history = model.fit(

    X_train,
    y_train,

    validation_split=0.2,

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=callbacks,

    shuffle=False,

    verbose=1
)

# ==========================================
# 14. EVALUATE MODEL
# ==========================================

print("\nMODEL EVALUATION")

results = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

for name, value in zip(model.metrics_names, results):
    print(f"{name}: {value:.4f}")

# Generate predictions
predictions = model.predict(X_test)

# Convert probabilities to binary classes
y_pred = (predictions >= 0.5).astype(int).flatten()

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", accuracy * 100, "%")

# Classification report
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["No Rain", "Rain"],
        zero_division=0
    )
)

# ==========================================
# 15. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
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

plt.title("Weather Classification - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")
plt.show()

# ==========================================
# 16. ACCURACY AND LOSS GRAPHS
# ==========================================

# Accuracy graph
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("LSTM Training and Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("outputs/accuracy.png")
plt.show()

# Loss graph
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("LSTM Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("outputs/loss.png")
plt.show()

# ==========================================
# 17. SAVE MODEL AND PREPROCESSOR
# ==========================================

model.save("models/weather_lstm_final.keras")

joblib.dump(
    preprocessor,
    "models/weather_preprocessor.pkl"
)

# Save feature information
joblib.dump(
    {
        "feature_columns": feature_columns,
        "sequence_length": SEQUENCE_LENGTH,
        "split_date": str(split_date)
    },
    "models/weather_config.pkl"
)

print("\n===================================")
print("WEATHER CLASSIFICATION COMPLETED")
print("===================================")

print("Model saved successfully!")
print("Preprocessor saved successfully!")
print("Results saved inside outputs folder!")