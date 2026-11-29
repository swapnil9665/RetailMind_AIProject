import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ==========================================
# PROJECT PATHS
# ==========================================

# Locate project root, dataset, model, and output folders
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "fashion-product-images-small"
IMAGES_DIR = DATA_DIR / "images"
STYLES_PATH = DATA_DIR / "styles.csv"

MODELS_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "output"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "day6_fashion_cnn.keras"
CONFUSION_MATRIX_PATH = OUTPUT_DIR / "day6_cnn_confusion_matrix.png"


# ==========================================
# STEP 1: PROTOTYPE CNN ON FASHION-MNIST
# ==========================================

def build_cnn(input_shape, num_classes, augmentation=None):
    """Build a lightweight Conv -> Pool -> Dropout -> Dense CNN."""
    model = keras.Sequential()
    model.add(layers.Input(shape=input_shape))

    # Apply data augmentation during training if provided
    if augmentation is not None:
        model.add(augmentation)

    # First convolution block: extract basic edges and shapes
    model.add(layers.Conv2D(16, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Second convolution block: extract deeper clothing patterns
    model.add(layers.Conv2D(32, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Third convolution block: keep feature map compact for low-spec hardware
    model.add(layers.Conv2D(32, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Flatten 2D feature maps into 1D vector for classification
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def run_fashion_mnist_prototype():
    """Quickly validate the CNN design on a lightweight Fashion-MNIST subset."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

    # Use a small subset and fewer epochs for lightweight CPU execution
    x_train = x_train[:5000].astype("float32") / 255.0
    y_train = y_train[:5000]
    x_test = x_test[:1000].astype("float32") / 255.0
    y_test = y_test[:1000]

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    model = build_cnn(input_shape=(28, 28, 1), num_classes=10)
    model.fit(x_train, y_train, epochs=3, batch_size=64, validation_split=0.1)

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Fashion-MNIST Prototype -> Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")


# ==========================================
# STEP 2: LOAD & AUGMENT FASHION PRODUCT IMAGES
# ==========================================

def load_fashion_product_data(img_size=(96, 96), batch_size=32, max_samples=2000):
    """Load a lightweight subset of product images and labels from styles.csv."""
    image_paths = []
    labels = []

    # Read product ID and masterCategory from styles.csv
    with open(STYLES_PATH, mode="r", encoding="utf-8", errors="ignore") as file:
        reader = csv.DictReader(file)
        for row in reader:
            product_id = row.get("id")
            category = row.get("masterCategory")
            if not product_id or not category:
                continue

            img_path = IMAGES_DIR / f"{product_id}.jpg"
            if img_path.exists():
                image_paths.append(str(img_path))
                labels.append(category)
                if len(image_paths) >= max_samples:
                    break

    # Map text category names to integer IDs (0, 1, 2, ...)
    class_names = sorted(set(labels))
    label_to_id = {name: idx for idx, name in enumerate(class_names)}
    label_ids = np.array([label_to_id[name] for name in labels], dtype=np.int32)
    image_paths = np.array(image_paths)

    # Shuffle before splitting 80% train / 20% validation
    rng = np.random.default_rng(seed=42)
    indices = rng.permutation(len(image_paths))
    image_paths = image_paths[indices]
    label_ids = label_ids[indices]

    split_idx = int(0.8 * len(image_paths))
    train_paths, val_paths = image_paths[:split_idx], image_paths[split_idx:]
    train_labels, val_labels = label_ids[:split_idx], label_ids[split_idx:]

    def preprocess_image(path, label):
        img_bytes = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img_bytes, channels=3)
        img = tf.image.resize(img, img_size)
        img = img / 255.0  # Normalize pixels to [0, 1]
        return img, label

    train_ds = (
        tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
        .map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
        .map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    return train_ds, val_ds, class_names


# ==========================================
# STEP 3, 4 & 5: TRAIN, EVALUATE & SAVE MODEL
# ==========================================

def main():
    # Step 1: Validate CNN architecture on Fashion-MNIST
    print("Step 1: Prototyping CNN on Fashion-MNIST...")
    run_fashion_mnist_prototype()

    # Step 2: Load Fashion Product Images and define data augmentation
    print("\nStep 2: Loading Fashion Product Images dataset...")
    train_ds, val_ds, class_names = load_fashion_product_data()
    print("Categories:", class_names)

    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
    ])

    # Step 3: Build and train lightweight CNN on product categories
    print("\nStep 3: Training lightweight CNN on Fashion Product Images...")
    model = build_cnn(
        input_shape=(96, 96, 3),
        num_classes=len(class_names),
        augmentation=data_augmentation
    )
    model.fit(train_ds, validation_data=val_ds, epochs=5)

    val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)
    print(f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}")

    # Step 4: Build and save confusion matrix
    print("\nStep 4: Generating Confusion Matrix...")
    y_true = np.concatenate([y.numpy() for _, y in val_ds], axis=0)
    y_pred_probs = model.predict(val_ds, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=len(class_names)).numpy()
    print("Confusion Matrix:\n", cm)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title("Day 6 CNN Confusion Matrix")
    plt.xlabel("Predicted Category")
    plt.ylabel("Actual Category")
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    plt.close()
    print("Confusion matrix saved:", CONFUSION_MATRIX_PATH)

    # Step 5: Save trained catalog classifier
    print("\nStep 5: Saving catalog classifier...")
    model.save(MODEL_PATH)
    print("Catalog CNN model saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
