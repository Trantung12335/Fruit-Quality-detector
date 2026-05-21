"""
train.py — Transfer Learning with MobileNetV2
=============================================
Dataset structure expected:
    dataset/
        Good Banana/
            img1.jpg
            img2.jpg
            ...
        Bad Banana/
            img1.jpg
            ...
        Acceptable Banana/   ← optional 3rd class
            ...

Steps:
    1. Download dataset (see README)
    2. pip install -r requirements.txt
    3. python train.py
    4. Output: banana_model.h5 + labels.txt
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_DIR  = "dataset"        # folder with subfolders per class
IMG_SIZE     = (224, 224)       # MobileNetV2 standard input size
BATCH_SIZE   = 16
EPOCHS_FROZEN  = 10             # Phase 1: train only classifier head
EPOCHS_FINETUNE = 20            # Phase 2: fine-tune top layers of MobileNetV2
LEARNING_RATE   = 1e-3
FINETUNE_LR     = 1e-5
OUTPUT_MODEL    = "banana_model.h5"
OUTPUT_LABELS   = "labels.txt"

print("=" * 60)
print("  Banana Quality Classifier — Transfer Learning Training")
print("=" * 60)

# ── 1. Data Pipeline with Augmentation ───────────────────────────────────────
print("\n[1/5] Loading dataset with augmentation...")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    # Data augmentation to reduce overfitting
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode="nearest",
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
)

train_gen = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    seed=42,
)

val_gen = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=42,
)

NUM_CLASSES = len(train_gen.class_indices)
CLASS_NAMES = list(train_gen.class_indices.keys())
print(f"    Classes ({NUM_CLASSES}): {CLASS_NAMES}")
print(f"    Training samples:   {train_gen.samples}")
print(f"    Validation samples: {val_gen.samples}")

# Save labels.txt
with open(OUTPUT_LABELS, "w") as f:
    for i, name in enumerate(CLASS_NAMES):
        f.write(f"{i} {name}\n")
print(f"    Saved: {OUTPUT_LABELS}")

# ── 2. Build Model — Phase 1: Frozen base ────────────────────────────────────
print("\n[2/5] Building Transfer Learning model (MobileNetV2 base)...")

# Load MobileNetV2 pretrained on ImageNet, exclude top classifier
base_model = MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,       # Remove ImageNet classifier
    weights="imagenet",      # Use pretrained weights
)

# Freeze ALL base layers — only train our custom head
base_model.trainable = False

print(f"    Base model layers: {len(base_model.layers)}")
print(f"    Trainable layers:  0 (frozen)")

# Custom classification head
inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
x = base_model(inputs, training=False)   # training=False keeps BN frozen
x = layers.GlobalAveragePooling2D()(x)  # reduce spatial dims
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.4)(x)              # regularization
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs, outputs)
model.summary(line_length=80)

# ── 3. Phase 1 Training — Head only ──────────────────────────────────────────
print("\n[3/5] Phase 1 — Training classifier head (base frozen)...")

model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_p1 = [
    EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
]

history_p1 = model.fit(
    train_gen,
    epochs=EPOCHS_FROZEN,
    validation_data=val_gen,
    callbacks=callbacks_p1,
    verbose=1,
)

val_acc_p1 = max(history_p1.history["val_accuracy"])
print(f"\n    Phase 1 best val accuracy: {val_acc_p1*100:.1f}%")

# ── 4. Phase 2 Fine-tuning — Unfreeze top layers ──────────────────────────────
print("\n[4/5] Phase 2 — Fine-tuning top layers of MobileNetV2...")

# Unfreeze the top 30 layers of the base model
base_model.trainable = True
FINETUNE_FROM = len(base_model.layers) - 30

for layer in base_model.layers[:FINETUNE_FROM]:
    layer.trainable = False

trainable_count = sum(1 for l in base_model.layers if l.trainable)
print(f"    Unfrozen layers: {trainable_count} / {len(base_model.layers)}")

# Recompile with very low learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(FINETUNE_LR),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_p2 = [
    EarlyStopping(monitor="val_accuracy", patience=7, restore_best_weights=True, verbose=1),
    ModelCheckpoint(OUTPUT_MODEL, monitor="val_accuracy", save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, verbose=1),
]

history_p2 = model.fit(
    train_gen,
    epochs=EPOCHS_FINETUNE,
    validation_data=val_gen,
    callbacks=callbacks_p2,
    verbose=1,
)

val_acc_p2 = max(history_p2.history["val_accuracy"])
print(f"\n    Phase 2 best val accuracy: {val_acc_p2*100:.1f}%")

# ── 5. Save & Plot ────────────────────────────────────────────────────────────
print(f"\n[5/5] Saving model to {OUTPUT_MODEL}...")
model.save(OUTPUT_MODEL)

# Plot training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
all_acc  = history_p1.history["accuracy"]  + history_p2.history["accuracy"]
all_val  = history_p1.history["val_accuracy"] + history_p2.history["val_accuracy"]
all_loss = history_p1.history["loss"] + history_p2.history["loss"]
all_vloss= history_p1.history["val_loss"] + history_p2.history["val_loss"]

ep = range(1, len(all_acc) + 1)
ft_start = len(history_p1.history["accuracy"]) + 1

axes[0].plot(ep, all_acc,  label="Train Accuracy")
axes[0].plot(ep, all_val,  label="Val Accuracy")
axes[0].axvline(ft_start, color="gray", linestyle="--", label="Fine-tune start")
axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].set_xlabel("Epoch")

axes[1].plot(ep, all_loss,  label="Train Loss")
axes[1].plot(ep, all_vloss, label="Val Loss")
axes[1].axvline(ft_start, color="gray", linestyle="--", label="Fine-tune start")
axes[1].set_title("Loss"); axes[1].legend(); axes[1].set_xlabel("Epoch")

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
print("    Saved: training_curves.png")

print("\n" + "=" * 60)
print(f"  DONE — Final val accuracy: {val_acc_p2*100:.1f}%")
print(f"  Model: {OUTPUT_MODEL}")
print(f"  Labels: {OUTPUT_LABELS}")
print("=" * 60)
