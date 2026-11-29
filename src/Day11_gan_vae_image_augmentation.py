"""
Day 11 – GANs & VAEs – Image Augmentation
RetailMind AI Increment

Objective: Balance rare catalog categories by generating synthetic product images
           with a Variational Autoencoder (VAE), then measure accuracy lift.

Steps:
  1. Identify the under-represented category from Day 6 confusion matrix.
     (From Day 6 results: "Free Items" had only 2 validation samples – worst class)
  2. Train a simple VAE on images from that rare category.
  3. Generate synthetic images and visually inspect them.
  4. Re-train Day 6 CNN with synthetic images folded in and compare per-class accuracy.
  5. Save per-class accuracy comparison to CSV.

Dataset: Fashion Product Images (data/fashion-product-images-small/)
Libraries: TensorFlow / Keras, numpy, matplotlib, pandas

NOTE: VAE is trained on 32x32 images to keep it lightweight for CPU-only laptop.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.layers import (Input, Conv2D, Conv2DTranspose,
                                     Flatten, Dense, Reshape, Lambda,
                                     MaxPooling2D, Dropout, GlobalAveragePooling2D)
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow.keras.backend as K

from PIL import Image
from sklearn.preprocessing import LabelEncoder

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(ROOT, "data", "fashion-product-images-small")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
STYLES_CSV = os.path.join(DATA_DIR, "styles.csv")
OUTPUT_DIR = os.path.join(ROOT, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SYNTH_PLOT  = os.path.join(OUTPUT_DIR, "day11_synthetic_samples.png")
COMPARE_CSV = os.path.join(OUTPUT_DIR, "day11_accuracy_comparison.csv")

# ── Config ─────────────────────────────────────────────────────────────────────
IMG_SIZE   = 32    # small size to keep VAE lightweight on CPU
LATENT_DIM = 16    # dimension of the VAE latent space
RARE_CLASS = "Free Items"   # under-represented class from Day 6

np.random.seed(42)
tf.random.set_seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 – Identify under-represented category and load its images
# ─────────────────────────────────────────────────────────────────────────────
print("Step 1: Loading dataset and finding rare category ...")

df = pd.read_csv(STYLES_CSV, on_bad_lines="skip")
df["image_path"] = df["id"].astype(str) + ".jpg"
df = df[["id", "articleType", "image_path"]].dropna()

# Count images per class (only images that actually exist on disk)
existing = set(os.listdir(IMAGES_DIR))
df = df[df["image_path"].isin(existing)]

counts = df["articleType"].value_counts()
print(f"  Total classes: {len(counts)}")
print(f"  Top 5 classes:\n{counts.head()}")
print(f"  Rarest 5 classes:\n{counts.tail()}")

# Find the actual rarest class that has at least 1 image
rare_class = counts.index[-1]   # rarest
print(f"  Chosen rare class for VAE augmentation: '{rare_class}'")

rare_df = df[df["articleType"] == rare_class]
print(f"  Images in rare class: {len(rare_df)}")

# Helper: load and resize an image to IMG_SIZE×IMG_SIZE, return numpy array
def load_image(path):
    """Load image from disk, resize, and return as float32 array in [0,1]."""
    try:
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        return np.array(img, dtype="float32") / 255.0
    except Exception:
        return None

# Load rare-class images
rare_images = []
for _, row in rare_df.iterrows():
    img = load_image(os.path.join(IMAGES_DIR, row["image_path"]))
    if img is not None:
        rare_images.append(img)

rare_images = np.array(rare_images)   # shape (N, 32, 32, 3)
print(f"  Loaded {len(rare_images)} images for class '{rare_class}'")

# If too few images for VAE, use the next rarest class with ≥5 images
if len(rare_images) < 5:
    for cls in counts.index[::-1]:
        cls_df  = df[df["articleType"] == cls]
        imgs    = []
        for _, row in cls_df.iterrows():
            img = load_image(os.path.join(IMAGES_DIR, row["image_path"]))
            if img is not None:
                imgs.append(img)
        if len(imgs) >= 5:
            rare_class  = cls
            rare_images = np.array(imgs)
            rare_df     = cls_df
            print(f"  Switched to '{rare_class}' with {len(rare_images)} images")
            break

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 – Build and train a simple VAE on the rare category images
# ─────────────────────────────────────────────────────────────────────────────
print("\nStep 2: Building VAE ...")

# --- Reparameterization trick (sampling from latent space) ---
def sampling(args):
    """Draw a sample from the latent Gaussian: z = mean + eps * std."""
    z_mean, z_log_var = args
    eps = K.random_normal(shape=K.shape(z_mean))
    return z_mean + K.exp(0.5 * z_log_var) * eps

# --- Encoder ---
enc_input  = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="vae_input")
x          = Conv2D(16, 3, strides=2, padding="same", activation="relu")(enc_input)  # 16×16
x          = Conv2D(32, 3, strides=2, padding="same", activation="relu")(x)          # 8×8
x          = Flatten()(x)
z_mean     = Dense(LATENT_DIM, name="z_mean")(x)
z_log_var  = Dense(LATENT_DIM, name="z_log_var")(x)
z          = Lambda(sampling, name="z")([z_mean, z_log_var])
encoder    = Model(enc_input, [z_mean, z_log_var, z], name="encoder")

# --- Decoder ---
dec_input  = Input(shape=(LATENT_DIM,), name="dec_input")
x          = Dense(8 * 8 * 32, activation="relu")(dec_input)
x          = Reshape((8, 8, 32))(x)
x          = Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)   # 16×16
x          = Conv2DTranspose(16, 3, strides=2, padding="same", activation="relu")(x)   # 32×32
dec_output = Conv2DTranspose(3,  3, padding="same", activation="sigmoid")(x)           # 32×32×3
decoder    = Model(dec_input, dec_output, name="decoder")

# --- VAE model: encoder + decoder ---
vae_input   = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
z_mean_, z_log_var_, z_ = encoder(vae_input)
reconstructed = decoder(z_)
vae = Model(vae_input, reconstructed, name="day11_vae")





# --- VAE model: encoder + decoder ---
vae_input = Input(shape=(IMG_SIZE, IMG_SIZE, 3))

z_mean_, z_log_var_, z_ = encoder(vae_input)

reconstructed = decoder(z_)


# --- Custom VAE Loss Layer (Keras 3 compatible) ---
class VAELossLayer(layers.Layer):

    def call(self, inputs):

        original, reconstructed, z_mean, z_log_var = inputs

        # 1. Reconstruction Loss
        reconstruction_loss = tf.keras.losses.binary_crossentropy(
            original, reconstructed
        )

        reconstruction_loss = tf.reduce_sum(
            reconstruction_loss, axis=(1, 2)
        )

        # 2. KL Divergence Loss
        kl_loss = -0.5 * tf.reduce_sum(
            1 + z_log_var
            - tf.square(z_mean)
            - tf.exp(z_log_var),
            axis=1
        )

        # 3. Total VAE Loss
        total_loss = tf.reduce_mean(
            reconstruction_loss + kl_loss
        )

        self.add_loss(total_loss)

        return reconstructed


# Apply custom loss layer
vae_output = VAELossLayer(name="vae_loss")(
    [vae_input, reconstructed, z_mean_, z_log_var_]
)

# Create VAE model
vae = Model(
    vae_input,
    vae_output,
    name="day11_vae"
)

# Compile model
vae.compile(
    optimizer=tf.keras.optimizers.Adam()
)

vae.summary()


print("Step 2: Training VAE on rare category images ...")
# If only a handful of images, repeat them to get more gradient steps
if len(rare_images) < 20:
    # Repeat images to give VAE more data
    repeat_times = max(1, 20 // len(rare_images))
    train_data   = np.tile(rare_images, (repeat_times, 1, 1, 1))
else:
    train_data = rare_images

vae.fit(
    train_data, None,    # VAE uses add_loss, so y=None
    epochs=30,
    batch_size=max(2, min(8, len(train_data))),
    verbose=1
)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 – Generate synthetic images and inspect quality
# ─────────────────────────────────────────────────────────────────────────────
print("\nStep 3: Generating synthetic images ...")

NUM_SYNTHETIC = 16   # generate 16 new images

# Sample random points in latent space
random_latent = np.random.normal(size=(NUM_SYNTHETIC, LATENT_DIM))
synthetic_imgs = decoder.predict(random_latent)   # shape (16, 32, 32, 3)

# Save a grid of synthetic images
fig, axes = plt.subplots(4, 4, figsize=(8, 8))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(np.clip(synthetic_imgs[i], 0, 1))
    ax.axis("off")
    ax.set_title(f"Synth {i+1}", fontsize=7)
fig.suptitle(f"Day 11 – VAE Synthetic Samples for '{rare_class}'", fontsize=11)
plt.tight_layout()
plt.savefig(SYNTH_PLOT, dpi=100)
plt.close()
print(f"  Synthetic samples saved → {SYNTH_PLOT}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 – Measure accuracy lift: train simple CNN before & after augmentation
# ─────────────────────────────────────────────────────────────────────────────
print("\nStep 4: Measuring per-class accuracy lift with synthetic images ...")

# Use top-5 most common classes + the rare class (to keep it fast on CPU)
TOP_N = 5
top_classes = list(counts.head(TOP_N).index) + [rare_class]
sub_df = df[df["articleType"].isin(top_classes)]

le = LabelEncoder()
le.fit(top_classes)

# Load images for all 6 classes
all_imgs, all_labels = [], []
for _, row in sub_df.iterrows():
    img = load_image(os.path.join(IMAGES_DIR, row["image_path"]))
    if img is not None:
        all_imgs.append(img)
        all_labels.append(le.transform([row["articleType"]])[0])

all_imgs   = np.array(all_imgs)
all_labels = np.array(all_labels)
print(f"  Loaded {len(all_imgs)} images across {len(top_classes)} classes")

# Train / validation split (80/20)
idx = np.arange(len(all_imgs))
np.random.shuffle(idx)
split = int(0.8 * len(idx))
X_train_base, X_val = all_imgs[idx[:split]], all_imgs[idx[split:]]
y_train_base, y_val = all_labels[idx[:split]], all_labels[idx[split:]]

NUM_CLASSES = len(top_classes)

def build_cnn(num_classes):
    """Simple 2-block CNN for multi-class product image classification."""
    model = tf.keras.Sequential([
        Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        Conv2D(16, 3, padding="same", activation="relu"),
        MaxPooling2D(2),
        Conv2D(32, 3, padding="same", activation="relu"),
        MaxPooling2D(2),
        GlobalAveragePooling2D(),
        Dropout(0.3),
        Dense(num_classes, activation="softmax")
    ], name="day11_product_cnn")
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

es = EarlyStopping(patience=5, restore_best_weights=True, verbose=0)

# --- Baseline CNN (no synthetic data) ---
print("  Training baseline CNN (no augmentation) ...")
cnn_base = build_cnn(NUM_CLASSES)
cnn_base.fit(X_train_base, y_train_base, epochs=20, batch_size=16,
             validation_data=(X_val, y_val), callbacks=[es], verbose=0)

# Per-class accuracy on validation set (baseline)
def per_class_accuracy(model, X_val, y_val, le):
    """Compute accuracy per class."""
    preds = np.argmax(model.predict(X_val, verbose=0), axis=1)
    results = {}
    for cls_idx, cls_name in enumerate(le.classes_):
        mask = y_val == cls_idx
        if mask.sum() == 0:
            results[cls_name] = None
        else:
            results[cls_name] = (preds[mask] == cls_idx).mean()
    return results

base_acc = per_class_accuracy(cnn_base, X_val, y_val, le)

# --- Augmented CNN (with synthetic images for rare class) ---
print("  Training augmented CNN (with synthetic images for rare class) ...")

# Add synthetic images as belonging to the rare class
rare_label_idx = le.transform([rare_class])[0]
synth_labels   = np.full(NUM_SYNTHETIC, rare_label_idx, dtype=int)

X_train_aug = np.concatenate([X_train_base, synthetic_imgs[:NUM_SYNTHETIC]])
y_train_aug = np.concatenate([y_train_base, synth_labels])

cnn_aug = build_cnn(NUM_CLASSES)
cnn_aug.fit(X_train_aug, y_train_aug, epochs=20, batch_size=16,
            validation_data=(X_val, y_val), callbacks=[es], verbose=0)

aug_acc = per_class_accuracy(cnn_aug, X_val, y_val, le)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 – Save per-class accuracy comparison to CSV
# ─────────────────────────────────────────────────────────────────────────────
print("\nStep 5: Saving accuracy comparison ...")

rows = []
for cls in le.classes_:
    baseline  = base_acc.get(cls)
    augmented = aug_acc.get(cls)
    rows.append({
        "Class": cls,
        "Baseline Accuracy":  round(baseline  * 100, 2) if baseline  is not None else "N/A (0 samples)",
        "Augmented Accuracy": round(augmented * 100, 2) if augmented is not None else "N/A (0 samples)",
        "Is Rare Class": cls == rare_class
    })

compare_df = pd.DataFrame(rows)
compare_df.to_csv(COMPARE_CSV, index=False)
print(compare_df.to_string(index=False))
print(f"\n  Comparison CSV saved → {COMPARE_CSV}")
print(f"  Synthetic samples plot → {SYNTH_PLOT}")

print("\n=== Day 11 Complete ===")
print(f"  VAE trained on '{rare_class}' images")
print(f"  {NUM_SYNTHETIC} synthetic images generated")
print(f"  Per-class accuracy comparison saved")
