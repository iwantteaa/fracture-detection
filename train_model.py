# ------------------------------
# FIXED train_model.py
# ------------------------------

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import numpy as np

IMG_SIZE = 224
BATCH_SIZE = 16

# ------------------------------
# DATA GENERATORS
# ------------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],   # NEW: helps generalize X-ray brightness
    fill_mode='nearest'
)

train = datagen.flow_from_directory(
    "../dataset",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training',
    shuffle=True
)

val = datagen.flow_from_directory(
    "../dataset",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

# ------------------------------
# CLASS INDICES — CRITICAL
# ------------------------------
# This tells us which folder → which number
# Example output: {'fractured': 0, 'normal': 1}
print("CLASS INDICES:", train.class_indices)

# Save class indices to a file so app.py can read them reliably
import json
with open("../class_indices.json", "w") as f:
    json.dump(train.class_indices, f)
print("✅ Saved class_indices.json")

# ------------------------------
# AUTO CLASS WEIGHTS (FIXED)
# ------------------------------
# Count actual samples per class from the generator
total_samples = train.samples
class_counts = {}
for label, idx in train.class_indices.items():
    # Count files in each subfolder
    import os
    folder = os.path.join("../dataset", label)
    count = len([f for f in os.listdir(folder)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))])
    class_counts[idx] = count
    print(f"  Class '{label}' (index {idx}): {count} images")

# Compute balanced weights: total / (n_classes * count_per_class)
n_classes = len(class_counts)
class_weight = {
    idx: total_samples / (n_classes * count)
    for idx, count in class_counts.items()
}
print("✅ Computed class weights:", class_weight)
# Example: fractured=2000, normal=400 → weights: {0: 0.6, 1: 3.0}
# This makes the model pay 5x more attention to 'normal' images

# ------------------------------
# MODEL — WITH FINE-TUNING
# ------------------------------
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# PHASE 1: Freeze all base layers first
base_model.trainable = False

x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(64, activation='relu')(x)
x = layers.Dropout(0.3)(x)
output = layers.Dense(1, activation='sigmoid')(x)

model = models.Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

print(f"\n{'='*50}")
print("PHASE 1: Training top layers only (10 epochs)")
print('='*50)

callbacks_phase1 = [
    EarlyStopping(monitor='val_auc', patience=4, restore_best_weights=True, mode='max'),
    ModelCheckpoint("../model_phase1.h5", monitor='val_auc', save_best_only=True, mode='max'),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
]

model.fit(
    train,
    validation_data=val,
    epochs=10,
    class_weight=class_weight,
    callbacks=callbacks_phase1
)

# ------------------------------
# PHASE 2: FINE-TUNE (KEY FIX)
# ------------------------------
# Unfreeze the last 30 layers of ResNet50 for fine-tuning
print(f"\n{'='*50}")
print("PHASE 2: Fine-tuning last 30 ResNet layers (20 epochs)")
print('='*50)

for layer in base_model.layers[-30:]:
    layer.trainable = True

# Use a much lower learning rate for fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

callbacks_phase2 = [
    EarlyStopping(monitor='val_auc', patience=6, restore_best_weights=True, mode='max'),
    ModelCheckpoint("../model.h5", monitor='val_auc', save_best_only=True, mode='max'),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-7)
]

history = model.fit(
    train,
    validation_data=val,
    epochs=20,
    class_weight=class_weight,
    callbacks=callbacks_phase2
)

# ------------------------------
# FIND OPTIMAL THRESHOLD
# ------------------------------
# Instead of blindly using 0.5, find the threshold that
# maximizes balanced accuracy on the validation set
print("\n🔍 Finding optimal prediction threshold...")

val.reset()
y_true = []
y_pred = []

for i in range(len(val)):
    batch_x, batch_y = val[i]
    preds = model.predict(batch_x, verbose=0).flatten()
    y_true.extend(batch_y)
    y_pred.extend(preds)
    if i >= len(val) - 1:
        break

y_true = np.array(y_true)
y_pred = np.array(y_pred)

best_threshold = 0.5
best_balanced_acc = 0.0

for threshold in np.arange(0.2, 0.8, 0.01):
    preds_binary = (y_pred >= threshold).astype(int)
    tp = np.sum((preds_binary == 1) & (y_true == 1))
    tn = np.sum((preds_binary == 0) & (y_true == 0))
    fp = np.sum((preds_binary == 1) & (y_true == 0))
    fn = np.sum((preds_binary == 0) & (y_true == 1))

    sensitivity = tp / (tp + fn + 1e-6)   # recall for positive class
    specificity = tn / (tn + fp + 1e-6)   # recall for negative class
    balanced_acc = (sensitivity + specificity) / 2

    if balanced_acc > best_balanced_acc:
        best_balanced_acc = balanced_acc
        best_threshold = threshold

print(f"✅ Optimal threshold: {best_threshold:.2f} (balanced accuracy: {best_balanced_acc:.3f})")

# Save threshold alongside class indices
with open("../class_indices.json", "r") as f:
    meta = json.load(f)

meta["threshold"] = round(float(best_threshold), 4)
with open("../class_indices.json", "w") as f:
    json.dump(meta, f, indent=2)

print("✅ Saved threshold to class_indices.json")
print("\n✅ model.h5 saved — ready for app.py")
print(f"   Final val AUC: {max(history.history['val_auc']):.4f}")