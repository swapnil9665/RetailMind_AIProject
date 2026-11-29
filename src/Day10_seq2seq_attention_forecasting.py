"""
Day 10 – Seq2Seq & Attention Forecasting
RetailMind AI Increment

Objective: Produce multi-horizon demand forecasts with attention for sharper planning.

Steps:
  1. Reshape the same synthetic sales data for Seq2Seq
     (encoder input = 8 past weeks, decoder output = 4 future weeks).
  2. Add an attention mechanism so the decoder focuses on the most relevant past days.
  3. Train the Seq2Seq model and compare multi-step accuracy against Day 9 single-step LSTM.
  4. Visualise attention weights to explain which history drives each forecast.
  5. Upgrade demand module to emit multi-week forecasts for procurement.

Dataset: Same synthetic store sales data from Day 9 (Rossmann-style).
Libraries: TensorFlow / Keras, numpy, matplotlib
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, LSTM, Dense, Dot,
                                     Activation, Concatenate, RepeatVector,
                                     TimeDistributed, Flatten)
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
OUTPUT_DIR = os.path.join(ROOT, "output")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH       = os.path.join(MODELS_DIR, "day10_seq2seq_demand_forecaster.keras")
FORECAST_PLOT    = os.path.join(OUTPUT_DIR,  "day10_seq2seq_forecast_plot.png")
ATTENTION_PLOT   = os.path.join(OUTPUT_DIR,  "day10_attention_weights.png")

# ── Reproducibility ────────────────────────────────────────────────────────────
np.random.seed(42)
tf.random.set_seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 – Regenerate the same synthetic sales data and reshape for Seq2Seq
# ─────────────────────────────────────────────────────────────────────────────
print("Step 1: Generating synthetic data and shaping for Seq2Seq ...")

weeks = 104
trend    = np.linspace(5000, 7000, weeks)
seasonal = 1500 * np.sin(2 * np.pi * np.arange(weeks) / 52)
noise    = np.random.normal(0, 300, weeks)
sales    = (trend + seasonal + noise).reshape(-1, 1)

# Scale to [0, 1]
scaler = MinMaxScaler()
sales_scaled = scaler.fit_transform(sales)

ENCODER_LEN = 8   # number of past weeks fed to encoder
DECODER_LEN = 4   # number of future weeks the decoder predicts

# Build encoder inputs and decoder targets
X_enc, Y_dec = [], []
for i in range(ENCODER_LEN, len(sales_scaled) - DECODER_LEN + 1):
    X_enc.append(sales_scaled[i - ENCODER_LEN : i, 0])          # 8-week input
    Y_dec.append(sales_scaled[i : i + DECODER_LEN, 0])           # 4-week target

X_enc = np.array(X_enc).reshape(-1, ENCODER_LEN, 1)   # (N, 8, 1)
Y_dec = np.array(Y_dec)                                 # (N, 4)

# Hold out last 10 samples for testing
TEST_SIZE = 10
X_train, X_test = X_enc[:-TEST_SIZE], X_enc[-TEST_SIZE:]
Y_train, Y_test = Y_dec[:-TEST_SIZE], Y_dec[-TEST_SIZE:]

print(f"  Train samples: {len(X_train)} | Test samples: {len(X_test)}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 – Build Seq2Seq with Attention using Keras functional API
# ─────────────────────────────────────────────────────────────────────────────
print("Step 2: Building Seq2Seq + Attention model ...")

# Custom Keras attention layer (must extend Layer so KerasTensors work)
class BahdanauAttention(tf.keras.layers.Layer):
    """Additive attention: weighted sum of encoder outputs."""
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.W = Dense(units, use_bias=False)
        self.V = Dense(1, use_bias=False)

    def call(self, encoder_output):
        # encoder_output: (batch, T, features)
        score   = self.V(tf.keras.activations.tanh(self.W(encoder_output)))  # (batch, T, 1)
        weights = tf.keras.activations.softmax(score, axis=1)                # (batch, T, 1)
        context = tf.keras.ops.sum(weights * encoder_output, axis=1)         # (batch, features)
        return context, tf.keras.ops.squeeze(weights, axis=-1)               # (batch,T)

# --- Shared encoder layers ---
enc_input  = Input(shape=(ENCODER_LEN, 1), name="encoder_input")
enc_output = LSTM(32, return_sequences=True, name="encoder_lstm")(enc_input)

attention_layer = BahdanauAttention(16, name="attention_layer")
context, attn_w = attention_layer(enc_output)   # context:(batch,32), attn_w:(batch,8)

dec_hidden = Dense(64, activation="relu", name="dec_hidden")(context)
dec_out    = Dense(DECODER_LEN, name="dec_output")(dec_hidden)

# Training model: input→dec_out only (simple MSE loss)
train_model = Model(inputs=enc_input, outputs=dec_out, name="day10_train_model")
train_model.compile(optimizer="adam", loss="mse")
train_model.summary()

# Full prediction model: also exposes attention weights
pred_model = Model(inputs=enc_input, outputs=[dec_out, attn_w], name="day10_seq2seq_attention")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 – Train and compare multi-step accuracy vs Day 9 single-step LSTM
# ─────────────────────────────────────────────────────────────────────────────
print("Step 3: Training Seq2Seq model ...")

train_model.fit(
    X_train, Y_train,
    epochs=50,
    batch_size=8,
    validation_split=0.1,
    verbose=1
)

# Evaluate: average MAE across all 4 future steps
preds_all   = pred_model.predict(X_test)   # [dec_out(10,4), attn_w(10,8)]
Y_pred_sc   = preds_all[0]                  # (10, 4) scaled predictions
attn_w_all  = preds_all[1]                  # (10, 8) attention weights

# Inverse-transform each of the 4 future steps (scaler expects shape (N,1))
Y_pred = np.hstack([
    scaler.inverse_transform(Y_pred_sc[:, i:i+1]) for i in range(DECODER_LEN)
])
Y_true = np.hstack([
    scaler.inverse_transform(Y_test[:, i:i+1]) for i in range(DECODER_LEN)
])

mae_seq2seq  = mean_absolute_error(Y_true.flatten(), Y_pred.flatten())
rmse_seq2seq = np.sqrt(mean_squared_error(Y_true.flatten(), Y_pred.flatten()))

# Reference Day 9 single-step LSTM error (approximated from same data)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM as LSTM_seq

X1, y1 = [], []
for i in range(ENCODER_LEN, len(sales_scaled)):
    X1.append(sales_scaled[i - ENCODER_LEN : i, 0])
    y1.append(sales_scaled[i, 0])
X1 = np.array(X1).reshape(-1, ENCODER_LEN, 1)
y1 = np.array(y1)

day9_model = Sequential([LSTM_seq(32, input_shape=(ENCODER_LEN, 1)), Dense(1)])
day9_model.compile(optimizer="adam", loss="mse")
day9_model.fit(X1[:-TEST_SIZE], y1[:-TEST_SIZE], epochs=30, batch_size=8, verbose=0)
y1_pred  = scaler.inverse_transform(day9_model.predict(X1[-TEST_SIZE:]))
y1_true  = scaler.inverse_transform(y1[-TEST_SIZE:].reshape(-1, 1))
mae_day9 = mean_absolute_error(y1_true, y1_pred)

print(f"\n  Day 9  single-step MAE : {mae_day9:.2f}")
print(f"  Day 10 multi-step  MAE : {mae_seq2seq:.2f} (4 future weeks)")
print(f"  Day 10 multi-step  RMSE: {rmse_seq2seq:.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 – Visualise forecast and attention weights
# ─────────────────────────────────────────────────────────────────────────────
print("Step 4: Saving forecast plot and attention weights ...")

# 4a – Forecast plot
fig, ax = plt.subplots(figsize=(10, 4))
x_ticks = range(len(Y_true))
ax.plot(x_ticks, Y_true[:, 0], label="Actual (week+1)",    marker="o", color="steelblue")
ax.plot(x_ticks, Y_pred[:, 0], label="Predicted (week+1)", marker="x", color="tomato", ls="--")
ax.plot(x_ticks, Y_true[:, 3], label="Actual (week+4)",    marker="s", color="green",  alpha=0.6)
ax.plot(x_ticks, Y_pred[:, 3], label="Predicted (week+4)", marker="+", color="orange", ls="--", alpha=0.6)
ax.set_title(f"Day 10 – Seq2Seq Multi-Step Forecast  |  MAE={mae_seq2seq:.0f}")
ax.set_xlabel("Test Sample Index")
ax.set_ylabel("Weekly Sales")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FORECAST_PLOT, dpi=100)
plt.close()
print(f"  Forecast plot saved → {FORECAST_PLOT}")

# 4b – Attention weights heatmap (first 5 test samples)
attn_weights = np.array(attn_w_all[:5])   # shape (5, ENCODER_LEN)

fig, ax = plt.subplots(figsize=(8, 4))
if HAS_SEABORN:
    sns.heatmap(
        attn_weights,
        annot=True, fmt=".2f",
        xticklabels=[f"w-{ENCODER_LEN - i}" for i in range(ENCODER_LEN)],
        yticklabels=[f"Sample {i+1}" for i in range(5)],
        cmap="YlOrRd", ax=ax
    )
else:
    im = ax.imshow(attn_weights, aspect="auto", cmap="YlOrRd")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(ENCODER_LEN))
    ax.set_xticklabels([f"w-{ENCODER_LEN - i}" for i in range(ENCODER_LEN)])
    ax.set_yticks(range(5))
    ax.set_yticklabels([f"Sample {i+1}" for i in range(5)])
    for r in range(attn_weights.shape[0]):
        for c in range(attn_weights.shape[1]):
            ax.text(c, r, f"{attn_weights[r, c]:.2f}", ha="center", va="center", fontsize=7)
ax.set_title("Day 10 – Attention Weights (which past weeks matter most?)")
ax.set_xlabel("Past Week (w-8 = oldest, w-1 = most recent)")
plt.tight_layout()
plt.savefig(ATTENTION_PLOT, dpi=100)
plt.close()
print(f"  Attention heatmap saved → {ATTENTION_PLOT}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 – Save the upgraded model (multi-week demand module for procurement)
# ─────────────────────────────────────────────────────────────────────────────
print("Step 5: Saving Seq2Seq demand forecaster ...")
pred_model.save(MODEL_PATH)
print(f"  Model saved → {MODEL_PATH}")

print("\n=== Day 10 Complete ===")
print(f"  Day 9 single-step MAE : {mae_day9:.2f}")
print(f"  Day 10 multi-step MAE : {mae_seq2seq:.2f}")
print(f"  Day 10 RMSE           : {rmse_seq2seq:.2f}")
print(f"  Plots : {FORECAST_PLOT}")
print(f"          {ATTENTION_PLOT}")
print(f"  Model : {MODEL_PATH}")
