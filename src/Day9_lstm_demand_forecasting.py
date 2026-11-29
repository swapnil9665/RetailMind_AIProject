"""
Day 9 – RNN / LSTM – Demand Forecasting
RetailMind AI Increment

Objective: Forecast product demand with an LSTM to inform inventory decisions.

Steps:
  1. Load (or generate) sales data and resample to weekly per-store time series.
  2. Frame supervised windows (look-back → next-step) and scale the series.
  3. Build and train a simple LSTM to predict next-period demand.
  4. Evaluate with MAE / RMSE and plot predicted vs actual.
  5. Save the forecaster as the demand module for inventory planning.

Dataset: Rossmann Store Sales (Kaggle). Since the dataset is not downloaded,
         we generate synthetic store sales data for demonstration.

Libraries: TensorFlow / Keras, pandas, numpy, matplotlib
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend (no pop-up window)
import matplotlib.pyplot as plt

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
OUTPUT_DIR = os.path.join(ROOT, "output")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH  = os.path.join(MODELS_DIR, "day9_lstm_demand_forecaster.keras")
OUTPUT_PATH = os.path.join(OUTPUT_DIR,  "day9_lstm_forecast_plot.png")

# ── Reproducibility ────────────────────────────────────────────────────────────
np.random.seed(42)
tf.random.set_seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 – Generate synthetic weekly store sales data (mimics Rossmann pattern)
# ─────────────────────────────────────────────────────────────────────────────
print("Step 1: Generating synthetic weekly store sales data ...")

# 2 years of weekly data = 104 weeks for one store
weeks = 104
dates = pd.date_range(start="2022-01-03", periods=weeks, freq="W")

# Trend + seasonality + noise  (simulates real retail pattern)
trend    = np.linspace(5000, 7000, weeks)             # slow upward trend
seasonal = 1500 * np.sin(2 * np.pi * np.arange(weeks) / 52)  # yearly cycle
noise    = np.random.normal(0, 300, weeks)            # random variation
sales    = trend + seasonal + noise

# Put into a DataFrame like Rossmann data
df = pd.DataFrame({"Date": dates, "Sales": sales})
df.set_index("Date", inplace=True)

print(f"  Weeks of data: {len(df)}")
print(f"  Sales range: {df['Sales'].min():.0f} – {df['Sales'].max():.0f}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 – Create supervised windows and scale the series
# ─────────────────────────────────────────────────────────────────────────────
print("Step 2: Creating supervised windows (look-back=8 weeks → predict next week) ...")

LOOK_BACK = 8   # number of past weeks the LSTM sees

# Scale to [0, 1]
scaler = MinMaxScaler()
sales_scaled = scaler.fit_transform(df[["Sales"]].values)   # shape (104, 1)

# Build X (input sequences) and y (next-step target)
X, y = [], []
for i in range(LOOK_BACK, len(sales_scaled)):
    X.append(sales_scaled[i - LOOK_BACK : i, 0])   # 8-week window
    y.append(sales_scaled[i, 0])                    # next week's sales

X = np.array(X)   # shape (96, 8)
y = np.array(y)   # shape (96,)

# Reshape X for LSTM: (samples, timesteps, features)
X = X.reshape(X.shape[0], X.shape[1], 1)

# Hold out the last 12 weeks for testing (≈ 3 months)
TEST_SIZE = 12
X_train, X_test = X[:-TEST_SIZE], X[-TEST_SIZE:]
y_train, y_test = y[:-TEST_SIZE], y[-TEST_SIZE:]

print(f"  Train samples: {len(X_train)} | Test samples: {len(X_test)}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 – Build and train LSTM
# ─────────────────────────────────────────────────────────────────────────────
print("Step 3: Building and training LSTM model ...")

model = Sequential([
    LSTM(32, input_shape=(LOOK_BACK, 1)),   # 32 units (lightweight for CPU)
    Dense(1)                                 # predict one value
], name="day9_lstm_demand_forecaster")

model.compile(optimizer="adam", loss="mse")
model.summary()

history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=8,
    validation_split=0.1,
    verbose=1
)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 – Evaluate: MAE / RMSE and plot predicted vs actual
# ─────────────────────────────────────────────────────────────────────────────
print("Step 4: Evaluating model ...")

# Predict on test set and inverse-transform back to original scale
y_pred_scaled = model.predict(X_test).flatten()
y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
y_true = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

mae  = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print(f"  Test MAE  : {mae:.2f}")
print(f"  Test RMSE : {rmse:.2f}")

# Plot predicted vs actual
test_dates = df.index[-TEST_SIZE:]

fig, axes = plt.subplots(2, 1, figsize=(10, 8))

# Top: full series + forecast region highlighted
axes[0].plot(df.index, df["Sales"], label="Full Sales Series", color="steelblue")
axes[0].axvspan(test_dates[0], test_dates[-1], alpha=0.15, color="orange", label="Test Window")
axes[0].set_title("Day 9 – Weekly Store Sales (Synthetic Rossmann-style Data)")
axes[0].set_ylabel("Sales")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Bottom: predicted vs actual for the test window
axes[1].plot(test_dates, y_true, label="Actual",    marker="o", color="steelblue")
axes[1].plot(test_dates, y_pred, label="Predicted", marker="x", color="tomato", linestyle="--")
axes[1].set_title(f"LSTM Forecast vs Actual  |  MAE={mae:.0f}  RMSE={rmse:.0f}")
axes[1].set_ylabel("Weekly Sales")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=100)
plt.close()
print(f"  Plot saved → {OUTPUT_PATH}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 – Save the model (demand module for inventory planning)
# ─────────────────────────────────────────────────────────────────────────────
print("Step 5: Saving LSTM demand forecaster model ...")
model.save(MODEL_PATH)
print(f"  Model saved → {MODEL_PATH}")

print("\n=== Day 9 Complete ===")
print(f"  MAE : {mae:.2f}")
print(f"  RMSE: {rmse:.2f}")
print(f"  Plot : {OUTPUT_PATH}")
print(f"  Model: {MODEL_PATH}")
