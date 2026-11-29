from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "fashion-product-images-small"
IMAGES_DIR = DATA_DIR / "images"
MODELS_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DAY7_MODEL_PATH = MODELS_DIR / "day7_mobilenetv2_transfer.keras"
OUTPUT_PATH = OUTPUT_DIR / "day8_gradcam_explanations.png"

# Same 5 masterCategory classes used in Day 6 and Day 7
CLASS_NAMES = ["Accessories", "Apparel", "Footwear", "Free Items", "Personal Care"]


# ==========================================
# STEP 2: COMPUTE GRAD-CAM HEATMAP
# ==========================================

def compute_gradcam(model, img_array):
    """Compute a Grad-CAM heatmap using the last conv features of Day 7 MobileNetV2."""
    # Find the nested MobileNetV2 backbone inside the saved Day 7 model
    rescaling_layer = model.layers[1]
    base_model = next(layer for layer in model.layers if isinstance(layer, keras.Model))
    head_layers = model.layers[model.layers.index(base_model) + 1:]

    # Find the last Conv2D layer inside MobileNetV2
    last_conv_layer = next(
        layer for layer in reversed(base_model.layers)
        if isinstance(layer, keras.layers.Conv2D)
    )

    # Create a model that outputs both the last conv map and the backbone output
    backbone_probe = keras.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, base_model.output]
    )

    # Record gradients of the predicted class score with respect to conv features
    with tf.GradientTape() as tape:
        x = rescaling_layer(img_array)
        conv_outputs, x = backbone_probe(x, training=False)
        tape.watch(conv_outputs)

        for layer in head_layers:
            x = layer(x, training=False)

        pred_index = tf.argmax(x[0])
        class_score = x[:, pred_index]

    # Average gradient importance across spatial height and width
    grads = tape.gradient(class_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight each conv channel by its importance and apply ReLU
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy(), int(pred_index.numpy()), float(x[0, pred_index].numpy())


# ==========================================
# STEP 4: SINGLE EXPLAINABLE VISION FUNCTION
# ==========================================

def explain_product_image(image_path, model, class_names=CLASS_NAMES, img_size=(96, 96)):
    """Predict product category and return Grad-CAM heatmap for one image."""
    # Load and preprocess image to [0, 1] matching Day 7 input format
    img = keras.utils.load_img(image_path, target_size=img_size)
    img_array = keras.utils.img_to_array(img) / 255.0
    batch_array = np.expand_dims(img_array, axis=0)

    heatmap, pred_idx, confidence = compute_gradcam(model, batch_array)

    # Resize heatmap to match original image dimensions for plotting
    heatmap_resized = tf.image.resize(
        np.expand_dims(heatmap, axis=-1),
        img_size
    ).numpy().squeeze()

    return {
        "predicted_label": class_names[pred_idx],
        "confidence": confidence,
        "image": img_array,
        "heatmap": heatmap_resized
    }


# ==========================================
# STEP 1 & 3: LOAD MODEL & OVERLAY HEATMAPS
# ==========================================

def main():
    # Step 1: Reuse the Day 7 transfer-learning classifier (no training needed)
    print("Loading Day 7 transfer learning model:", DAY7_MODEL_PATH)
    model = keras.models.load_model(DAY7_MODEL_PATH)

    # Pick up to 4 sample product images from the dataset
    sample_images = sorted(IMAGES_DIR.glob("*.jpg"))[:4]
    if not sample_images:
        raise FileNotFoundError(f"No sample images found in {IMAGES_DIR}")

    # Step 3: Overlay Grad-CAM heatmaps onto the product images with Matplotlib
    fig, axes = plt.subplots(1, len(sample_images), figsize=(4 * len(sample_images), 4))
    if len(sample_images) == 1:
        axes = [axes]

    for ax, img_path in zip(axes, sample_images):
        result = explain_product_image(img_path, model)

        ax.imshow(result["image"])
        ax.imshow(result["heatmap"], cmap="jet", alpha=0.45)
        ax.set_title(f"{result['predicted_label']} ({result['confidence']:.2%})")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH)
    plt.close()

    print("Grad-CAM visual explanations saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
