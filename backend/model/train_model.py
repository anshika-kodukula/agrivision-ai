import os
import json
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

# -----------------------------
# Configuration
# -----------------------------

DATASET_PATH = "dataset"
MODEL_PATH = "plant_disease_model.keras"
CLASS_FILE = "class_names.json"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20

# -----------------------------
# Load Dataset
# -----------------------------

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names

print("\nDetected Classes:\n")

for i, name in enumerate(class_names):
    print(f"{i+1}. {name}")

os.makedirs("model", exist_ok=True)

with open(CLASS_FILE, "w") as f:
    json.dump(class_names, f, indent=4)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# -----------------------------
# Data Augmentation
# -----------------------------

data_augmentation = Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2)
])
# -----------------------------
# MobileNetV2 Base Model
# -----------------------------

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

# -----------------------------
# Build Model
# -----------------------------

model = Sequential([
    layers.Input(shape=(224, 224, 3)),
    data_augmentation,
    layers.Lambda(preprocess_input),

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dropout(0.3),

    layers.Dense(256, activation="relu"),

    layers.Dropout(0.2),

    layers.Dense(len(class_names), activation="softmax")
])

# -----------------------------
# Compile Model
# -----------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# Callbacks
# -----------------------------

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=2,
    verbose=1
)

callbacks = [
    checkpoint,
    early_stop,
    reduce_lr
]

# -----------------------------
# Initial Training
# -----------------------------

print("\nStarting Initial Training...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=callbacks
)
# -----------------------------
# Fine Tuning
# -----------------------------

print("\nStarting Fine-Tuning...\n")

base_model.trainable = True

# Freeze all layers except the last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=callbacks
)

# -----------------------------
# Save Final Model
# -----------------------------

model.save(MODEL_PATH)

print("\n===================================")
print("Training Completed Successfully!")
print(f"Model saved at: {MODEL_PATH}")
print(f"Class names saved at: {CLASS_FILE}")
print("===================================\n")

# -----------------------------
# Final Evaluation
# -----------------------------

loss, accuracy = model.evaluate(val_ds)

print(f"\nValidation Accuracy: {accuracy * 100:.2f}%")
print(f"Validation Loss: {loss:.4f}")

print("\nAgriVision AI Model is Ready!")