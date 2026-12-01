import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

# ==========================================
# 1. GENERATE MOON CLASSIFICATION DATASET
# ==========================================

X, y = make_moons(
    n_samples=1000,
    noise=0.2,
    random_state=42
)

# Visualize Dataset
plt.figure(figsize=(6, 5))
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm')
plt.title("Moon Classification Dataset")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()


# ==========================================
# 2. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ==========================================
# 3. DEFINE THREE NEURAL NETWORK MODELS
# ==========================================

models = {

    "Model 1 (1x30)": Sequential([
        Input(shape=(2,)),
        Dense(30, activation='relu'),
        Dense(1, activation='sigmoid')
    ]),

    "Model 2 (2x15)": Sequential([
        Input(shape=(2,)),
        Dense(15, activation='relu'),
        Dense(15, activation='relu'),
        Dense(1, activation='sigmoid')
    ]),

    "Model 3 (3x10)": Sequential([
        Input(shape=(2,)),
        Dense(10, activation='relu'),
        Dense(10, activation='relu'),
        Dense(10, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
}


# ==========================================
# 4. TRAIN AND EVALUATE ALL MODELS
# ==========================================

results = {}
histories = {}

for name, model in models.items():

    print("\n================================")
    print("Training:", name)
    print("================================")

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=100,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )

    histories[name] = history

    # Evaluate Model
    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    # Predictions
    predictions = model.predict(X_test, verbose=0)
    y_pred = (predictions > 0.5).astype(int).flatten()

    # Store Results
    results[name] = {
        "Test Accuracy": accuracy_score(y_test, y_pred) * 100,
        "Test Loss": loss,
        "Training Accuracy": history.history['accuracy'][-1] * 100,
        "Validation Accuracy": history.history['val_accuracy'][-1] * 100
    }

    print("Test Accuracy:", round(accuracy * 100, 2), "%")
    print("Test Loss:", round(loss, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


# ==========================================
# 5. MODEL COMPARISON TABLE
# ==========================================

df = pd.DataFrame(results).T

print("\n================================")
print("FINAL MODEL COMPARISON")
print("================================")

print(df.round(2))


# ==========================================
# 6. ACCURACY COMPARISON GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    df.index,
    df["Test Accuracy"]
)

plt.title("Test Accuracy Comparison")
plt.xlabel("Neural Network Architecture")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 105)
plt.show()


# ==========================================
# 7. LOSS COMPARISON GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    df.index,
    df["Test Loss"]
)

plt.title("Test Loss Comparison")
plt.xlabel("Neural Network Architecture")
plt.ylabel("Loss")
plt.show()


# ==========================================
# 8. TRAINING ACCURACY COMPARISON
# ==========================================

plt.figure(figsize=(9, 5))

for name, history in histories.items():

    plt.plot(
        history.history['accuracy'],
        label=name
    )

plt.title("Training Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()


# ==========================================
# 9. DECISION BOUNDARY COMPARISON
# ==========================================

x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

grid = np.c_[xx.ravel(), yy.ravel()]
grid_scaled = scaler.transform(grid)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (name, model) in zip(axes, models.items()):

    predictions = model.predict(
        grid_scaled,
        verbose=0
    )

    Z = (predictions > 0.5).astype(int)
    Z = Z.reshape(xx.shape)

    ax.contourf(
        xx, yy, Z,
        alpha=0.3,
        cmap='coolwarm'
    )

    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=y,
        cmap='coolwarm',
        edgecolors='black'
    )

    ax.set_title(name)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")

plt.suptitle("Decision Boundary Comparison")
plt.tight_layout()
plt.show()


# ==========================================
# 10. SAVE RESULTS
# ==========================================

df.to_csv("model_comparison_results.csv")

print("\nResults saved to model_comparison_results.csv")
print("\nExperiment Completed Successfully!")
