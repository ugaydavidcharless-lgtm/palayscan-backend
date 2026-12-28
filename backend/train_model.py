# =========================================================================
# PALAYSCAN - HIGH-PRECISION MODEL TRAINER (train_model.py) - v2
# =========================================================================
# Upgrades over v1:
#   1. Stratified, NON-augmented validation split (v1 augmented the validation
#      images too, which made the reported accuracy unreliable).
#   2. Background-robust augmentation: random zoom, brightness/contrast/saturation
#      shifts, rotations/flips, sensor noise AND "leaf-on-a-desk" composites where
#      the leaf is shrunk onto black / dark-brown / wood / soil / paper canvases.
#      This teaches the network that dark or brown backgrounds are NOT disease.
#   3. Class-imbalance handling (Leaf Streak only has ~99 images): minority-class
#      oversampling + capped class weights + label smoothing.
#   4. Two-phase transfer learning: train the new head first, then fine-tune the
#      top ~70 layers of MobileNetV2 with a cosine-decay learning rate while
#      BatchNorm layers stay frozen (stable fine-tuning on small datasets).
#   5. Model selection by MACRO-F1 (every disease counts equally, so the small
#      classes are not ignored like they are with plain accuracy).
#   6. Safe install: the old rice_model.h5 / class_indices.json are backed up to
#      model_backups/ before being replaced, and a full per-class precision /
#      recall report is printed and saved.
#
# The saved model still takes RGB images scaled to [0, 1] at 224x224, so
# dl_analysis.py works with it unchanged.
#
# Usage:
#   python train_model.py                  # full training + install
#   python train_model.py --quick          # smoke test on a tiny subset (does not install)
#   python train_model.py --head-epochs 5 --fine-epochs 20
# =========================================================================

import os # Import OS module for file path manipulations
import sys # Import System module for exiting and logging
import json
import time
import random
import shutil
import argparse

import numpy as np

IMG_SIZE = 224          # MobileNetV2 input size (must match dl_analysis.py)
CACHE_SIZE = 240        # Images are cached slightly larger so random crops can zoom in
BATCH_SIZE = 32
SEED = 42
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def find_data_dir(dataset_dir):
    """Auto-detect the actual directory containing the classes (handles nested Kaggle downloads)."""
    actual_data_dir = dataset_dir
    for root, dirs, files in os.walk(dataset_dir):
        if len(dirs) >= 2 and not any(d.startswith('.') for d in dirs):
            actual_data_dir = root
            break
    return actual_data_dir


def merge_rust_into_others(actual_data_dir):
    """Group 'Rust' dataset folder into 'Others' class due to limited Rust samples."""
    rust_dir = os.path.join(actual_data_dir, "Rust")
    others_dir = os.path.join(actual_data_dir, "Others")
    if os.path.exists(rust_dir):
        print("[INFO] Merging 'Rust' images into 'Others' class folder due to limited dataset...")
        os.makedirs(others_dir, exist_ok=True)
        for fname in os.listdir(rust_dir):
            src_file = os.path.join(rust_dir, fname)
            dst_file = os.path.join(others_dir, f"rust_{fname}")
            if os.path.isfile(src_file):
                shutil.move(src_file, dst_file)
        try:
            os.rmdir(rust_dir)
        except Exception:
            pass
        print("[INFO] Successfully merged 'Rust' into 'Others'.")


def collect_split(data_dir, val_fraction, limit_per_class=None, min_train_per_class=600):
    """Stratified train/validation split with minority-class oversampling (train only)."""
    rng = random.Random(SEED)
    class_names = sorted(d for d in os.listdir(data_dir)
                         if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith('.'))
    train_items, val_items, summary = [], [], {}
    for idx, cls in enumerate(class_names):
        files = sorted(os.path.join(data_dir, cls, f) for f in os.listdir(os.path.join(data_dir, cls))
                       if f.lower().endswith(IMG_EXTS))
        rng.shuffle(files)
        if limit_per_class:
            files = files[:limit_per_class]
        n_val = max(1, int(round(len(files) * val_fraction)))
        val_files, train_files = files[:n_val], files[n_val:]
        target = min_train_per_class if not limit_per_class else 0
        oversampled = list(train_files)
        while train_files and len(oversampled) < target:
            oversampled.append(rng.choice(train_files))
        train_items += [(p, idx) for p in oversampled]
        val_items += [(p, idx) for p in val_files]
        summary[cls] = {"total": len(files), "train_unique": len(train_files),
                        "train_after_oversampling": len(oversampled), "val": len(val_files)}
    rng.shuffle(train_items)
    return class_names, train_items, val_items, summary


def build_datasets(tf, class_names, train_items, val_items):
    num_classes = len(class_names)
    AUTOTUNE = tf.data.AUTOTUNE

    def decode(path, label, size):
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, [size, size], antialias=True)
        img = tf.cast(tf.clip_by_value(tf.round(img), 0.0, 255.0), tf.uint8)
        return img, tf.one_hot(label, num_classes)

    # Typical backgrounds farmers shoot on (RGB, 0..1): black cloth, dark/medium/light
    # wood, soil, concrete grey, white paper, dark grey.
    bg_palette = tf.constant([
        [0.03, 0.03, 0.03], [0.12, 0.08, 0.05], [0.33, 0.20, 0.10], [0.55, 0.38, 0.22],
        [0.40, 0.30, 0.20], [0.25, 0.25, 0.25], [0.90, 0.90, 0.88], [0.60, 0.60, 0.58],
    ], tf.float32)

    def leaf_on_canvas(img):
        """Shrinks the photo and places it on a textured background canvas."""
        scale = tf.random.uniform([], 0.55, 0.90)
        new = tf.cast(scale * IMG_SIZE, tf.int32)
        small = tf.image.resize(img, [new, new])
        color = tf.gather(bg_palette, tf.random.uniform([], 0, bg_palette.shape[0], tf.int32))
        color = tf.clip_by_value(color + tf.random.uniform([3], -0.06, 0.06), 0.0, 1.0)
        texture = tf.image.resize(tf.random.normal([8, 8, 1], stddev=0.06), [IMG_SIZE, IMG_SIZE])
        canvas = tf.ones([IMG_SIZE, IMG_SIZE, 3]) * color + texture
        canvas = tf.clip_by_value(canvas + tf.random.normal([IMG_SIZE, IMG_SIZE, 3], stddev=0.015), 0.0, 1.0)
        oy = tf.random.uniform([], 0, IMG_SIZE - new + 1, tf.int32)
        ox = tf.random.uniform([], 0, IMG_SIZE - new + 1, tf.int32)
        placed = tf.image.pad_to_bounding_box(small, oy, ox, IMG_SIZE, IMG_SIZE)
        mask = tf.image.pad_to_bounding_box(tf.ones([new, new, 1]), oy, ox, IMG_SIZE, IMG_SIZE)
        return placed * mask + canvas * (1.0 - mask)

    def augment(img, label):
        img = tf.image.convert_image_dtype(img, tf.float32)  # uint8 -> [0, 1]
        # Random zoom-in crop (random resized crop)
        begin, size, _ = tf.image.sample_distorted_bounding_box(
            tf.shape(img), bounding_boxes=tf.constant([[[0.0, 0.0, 1.0, 1.0]]]),
            min_object_covered=0.0, aspect_ratio_range=(0.75, 1.33), area_range=(0.55, 1.0),
            use_image_if_no_bounding_boxes=True)
        img = tf.image.resize(tf.slice(img, begin, size), [IMG_SIZE, IMG_SIZE])
        # Orientation (rice leaves can appear in any direction)
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.rot90(img, tf.random.uniform([], 0, 4, tf.int32))
        # Lighting robustness (small hue shift only: lesion colour is diagnostic)
        img = tf.image.random_brightness(img, 0.20)
        img = tf.image.random_contrast(img, 0.70, 1.30)
        img = tf.image.random_saturation(img, 0.75, 1.25)
        img = tf.image.random_hue(img, 0.02)
        img = tf.clip_by_value(img, 0.0, 1.0)
        # Background robustness: leaf placed on black / brown / wood / paper canvas
        img = tf.cond(tf.random.uniform([]) < 0.35, lambda: leaf_on_canvas(img), lambda: img)
        # Sensor noise
        noise_on = tf.cast(tf.random.uniform([]) < 0.30, tf.float32)
        img = tf.clip_by_value(img + noise_on * tf.random.normal(tf.shape(img), stddev=0.02), 0.0, 1.0)
        return img, label

    def to_float(img, label):
        return tf.image.convert_image_dtype(img, tf.float32), label

    tr_paths = [p for p, _ in train_items]; tr_labels = [l for _, l in train_items]
    va_paths = [p for p, _ in val_items]; va_labels = [l for _, l in val_items]

    train_ds = (tf.data.Dataset.from_tensor_slices((tr_paths, tr_labels))
                .map(lambda p, l: decode(p, l, CACHE_SIZE), num_parallel_calls=AUTOTUNE)
                .ignore_errors()
                .cache()
                .shuffle(2048, seed=SEED, reshuffle_each_iteration=True)
                .map(augment, num_parallel_calls=AUTOTUNE)
                .batch(BATCH_SIZE)
                .prefetch(AUTOTUNE))
    val_ds = (tf.data.Dataset.from_tensor_slices((va_paths, va_labels))
              .map(lambda p, l: decode(p, l, IMG_SIZE), num_parallel_calls=AUTOTUNE)
              .ignore_errors()
              .cache()
              .map(to_float, num_parallel_calls=AUTOTUNE)
              .batch(BATCH_SIZE)
              .prefetch(AUTOTUNE))
    return train_ds, val_ds


def build_model(keras, num_classes):
    from keras import layers, regularizers
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")  # RGB in [0, 1]
    x = layers.Rescaling(2.0, offset=-1.0, name="to_mobilenet_range")(inputs)  # -> [-1, 1]
    base = keras.applications.MobileNetV2(include_top=False, weights="imagenet",
                                          input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False
    x = base(x, training=False)  # BatchNorm always in inference mode (stable fine-tuning)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="drop1")(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="fc")(x)
    x = layers.Dropout(0.4, name="drop2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)
    return keras.Model(inputs, outputs, name="palayscan_mobilenetv2"), base


def train():
    parser = argparse.ArgumentParser(description="Train the PalayScan rice disease model")
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--fine-epochs", type=int, default=20)
    parser.add_argument("--unfreeze", type=int, default=70, help="number of top MobileNetV2 layers to fine-tune")
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--samples-per-class", type=int, default=None, help="limit samples per class (e.g., 600) for faster balanced CPU training")
    parser.add_argument("--quick", action="store_true", help="tiny smoke test, does not install the model")
    args = parser.parse_args()

    try: # Start error protection block for dependencies
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf # Import TensorFlow core library
        import keras
    except ImportError: # Catch missing library errors
        print("[ERROR] TensorFlow is not installed. Please run 'pip install tensorflow'") # Advise user
        sys.exit(1) # Stop script execution

    random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
    os.chdir(_BASE_DIR)

    DATASET_DIR = "dataset" # Define the root folder containing training images
    if not os.path.exists(DATASET_DIR): # Check if the folder exists on disk
        print(f"[ERROR] Dataset folder '{DATASET_DIR}' not found in the backend folder.") # Log error
        print("Please create a 'dataset' folder and put the extracted Kaggle folders inside it.") # Advise user
        sys.exit(1) # Stop execution

    actual_data_dir = find_data_dir(DATASET_DIR)
    merge_rust_into_others(actual_data_dir)
    print(f"[INFO] Loading dataset from: {actual_data_dir}") # Log the source path

    limit = 40 if args.quick else args.samples_per_class
    head_epochs = 1 if args.quick else args.head_epochs
    fine_epochs = 1 if args.quick else args.fine_epochs

    class_names, train_items, val_items, summary = collect_split(actual_data_dir, args.val_split, limit)
    num_classes = len(class_names)
    if num_classes < 2: # Verify that at least two disease classes exist
        print("[ERROR] Less than 2 classes found. Please check dataset extraction.") # Log error
        sys.exit(1) # Stop execution
    print(f"[INFO] Found {num_classes} classes: {class_names}")
    for cls, s in summary.items():
        print(f"       {cls:12s} total={s['total']:5d}  train={s['train_unique']:5d} "
              f"(oversampled to {s['train_after_oversampling']})  val={s['val']}")

    # Capped, balanced class weights (computed on the oversampled training counts)
    counts = np.bincount([l for _, l in train_items], minlength=num_classes).astype(np.float64)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1))
    class_weight = {i: float(np.clip(w, 0.5, 3.0)) for i, w in enumerate(weights)}
    print(f"[INFO] Class weights: { {class_names[i]: round(w, 2) for i, w in class_weight.items()} }")

    train_ds, val_ds = build_datasets(tf, class_names, train_items, val_items)
    steps_per_epoch = int(np.ceil(len(train_items) / BATCH_SIZE))

    out_dir = os.path.join(_BASE_DIR, "model_backups")
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "quicktest_model.h5" if args.quick else "training_best.h5")

    # ---------------------------------------------------------
    # BUILD HIGH-PRECISION MODEL
    # ---------------------------------------------------------
    print("[INFO] Building High-Precision Model (MobileNetV2 transfer learning)...")
    model, base = build_model(keras, num_classes)

    def compile_model(lr):
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            metrics=["accuracy", keras.metrics.F1Score(average="macro", name="macro_f1")])

    # ---- PHASE 1: train the classification head only ----
    print(f"\n[PHASE 1] Training classifier head for {head_epochs} epoch(s)...")
    compile_model(1e-3)
    ckpt1 = keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_macro_f1", mode="max",
                                            save_best_only=True, verbose=1)
    t0 = time.time()
    hist1 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs,
                      class_weight=class_weight, callbacks=[ckpt1], verbose=2)
    best_phase1 = float(max(hist1.history.get("val_macro_f1", [0.0])))

    # ---- PHASE 2: fine-tune the top layers of MobileNetV2 ----
    base.trainable = True
    fine_tune_at = max(0, len(base.layers) - args.unfreeze)
    for i, layer in enumerate(base.layers):
        if i < fine_tune_at or isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False  # keep early layers + all BatchNorm frozen
    n_trainable = sum(1 for l in base.layers if l.trainable)
    print(f"\n[PHASE 2] Fine-tuning top {n_trainable} MobileNetV2 layers for up to {fine_epochs} epoch(s)...")
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-4, decay_steps=max(1, fine_epochs * steps_per_epoch), alpha=0.02)
    compile_model(schedule)
    ckpt2 = keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_macro_f1", mode="max",
                                            save_best_only=True, verbose=1,
                                            initial_value_threshold=best_phase1)
    early = keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max", patience=5,
                                          restore_best_weights=True, verbose=1)
    hist2 = model.fit(train_ds, validation_data=val_ds, epochs=fine_epochs,
                      class_weight=class_weight, callbacks=[ckpt2, early], verbose=2)
    train_minutes = (time.time() - t0) / 60.0

    # ---------------------------------------------------------
    # EVALUATE THE BEST CHECKPOINT ON THE UNTOUCHED VALIDATION SET
    # ---------------------------------------------------------
    print("\n[INFO] Evaluating best checkpoint on the validation set...")
    best_model = keras.models.load_model(ckpt_path, compile=False)
    y_true, y_prob = [], []
    for xb, yb in val_ds:
        y_prob.append(best_model(xb, training=False).numpy())
        y_true.append(np.argmax(yb.numpy(), axis=1))
    y_prob = np.concatenate(y_prob); y_true = np.concatenate(y_true)
    y_pred = np.argmax(y_prob, axis=1)

    from sklearn.metrics import classification_report, confusion_matrix
    report_txt = classification_report(y_true, y_pred, labels=list(range(num_classes)),
                                       target_names=class_names, digits=4, zero_division=0)
    report_dict = classification_report(y_true, y_pred, labels=list(range(num_classes)),
                                        target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    print("\n" + report_txt)
    print("Confusion matrix (rows = true, cols = predicted):")
    print("            " + " ".join(f"{c[:10]:>10s}" for c in class_names))
    for i, row in enumerate(cm):
        print(f"{class_names[i][:10]:>10s}  " + " ".join(f"{v:10d}" for v in row))

    if args.quick:
        print(f"\n[QUICK] Smoke test finished in {train_minutes:.1f} min. Model NOT installed ({ckpt_path}).")
        return

    # ---------------------------------------------------------
    # SAFE INSTALL (backup old model first)
    # ---------------------------------------------------------
    stamp = time.strftime("%Y%m%d_%H%M%S")
    MODEL_PATH = os.path.join(_BASE_DIR, "rice_model.h5") # Path where the final model will be saved
    IDX_PATH = os.path.join(_BASE_DIR, "class_indices.json")
    if os.path.exists(MODEL_PATH):
        shutil.copy2(MODEL_PATH, os.path.join(out_dir, f"rice_model_{stamp}.h5"))
    if os.path.exists(IDX_PATH):
        shutil.copy2(IDX_PATH, os.path.join(out_dir, f"class_indices_{stamp}.json"))
    print(f"[INFO] Previous model backed up to model_backups/ (stamp {stamp})")

    shutil.copy2(ckpt_path, MODEL_PATH)
    with open(IDX_PATH, "w") as f: # Save class indices (maps folder names to numerical IDs for later inference)
        json.dump({c: i for i, c in enumerate(class_names)}, f)
    np.save(os.path.join(_BASE_DIR, "val_predictions.npy"), y_prob)
    np.save(os.path.join(_BASE_DIR, "val_labels.npy"), y_true)

    history = {}
    for h in (hist1.history, hist2.history):
        for k, v in h.items():
            history.setdefault(k, []).extend(float(x) for x in v)
    with open(os.path.join(_BASE_DIR, "training_report.json"), "w") as f:
        json.dump({"trained_at": stamp, "minutes": round(train_minutes, 1), "classes": class_names,
                   "split": summary, "class_weight": class_weight, "report": report_dict,
                   "confusion_matrix": cm.tolist(), "history": history}, f, indent=2)

    print(f"\n[SUCCESS] Training complete in {train_minutes:.1f} min. "
          f"Macro-F1 = {report_dict['macro avg']['f1-score']:.4f}, Accuracy = {report_dict['accuracy']:.4f}")
    print(f"[SUCCESS] New model installed to '{MODEL_PATH}'. Restart the backend server to load it.")


if __name__ == "__main__": # Run check
    train() # Invoke training
