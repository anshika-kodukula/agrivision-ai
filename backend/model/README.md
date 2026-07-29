# Model directory

Place your trained PlantVillage model file here as:

```
backend/model/plant_disease_model.keras
```

This repository does not include a pre-trained model binary. Below is a
reference training script outline you can run in Google Colab / a local
GPU environment against the public **PlantVillage** (or "New Plant Diseases
Dataset — Augmented", 38 classes) dataset from Kaggle.

## Reference training script (`train.py`)

```python
import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 38
DATA_DIR = "PlantVillage/train"  # ImageFolder-style: DATA_DIR/<class_name>/*.jpg
VAL_DIR = "PlantVillage/valid"

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, label_mode="categorical"
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, label_mode="categorical"
)

# IMPORTANT: train_ds.class_names must match CLASS_NAMES order in
# backend/app/ml/disease_info.py — sort alphabetically (the default) or
# update disease_info.py to match your dataset's folder order.
print(train_ds.class_names)

normalization = layers.Rescaling(1.0 / 255)
train_ds = train_ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet"
)
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(NUM_CLASSES, activation="softmax"),
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=15)

# Optional: unfreeze top layers of the base model and fine-tune at a lower LR
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=10)

model.save("plant_disease_model.keras")
```

Then copy the resulting `plant_disease_model.keras` into this directory.
The backend will automatically pick it up on the next restart (or via the
`/api/health` endpoint, which reports `model_ready: true/false`).
