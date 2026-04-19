import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import numpy as np
import pandas as pd
import os
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# 1️⃣ Dataset Loading
# -------------------------------

def load_and_label_dataset(data_dir, metadata_file, image_size=(128, 128)):

    metadata_df = pd.read_csv(metadata_file)

    images = []
    labels = []

    png_metadata_df = metadata_df[
        metadata_df['image_properties_file_format'] == 'PNG'
    ].copy()

    for _, row in png_metadata_df.iterrows():

        file_path_relative = row['file_path']

        if 'clean_svg' in file_path_relative:
            continue

        image_path = os.path.join(data_dir, file_path_relative)

        if not os.path.exists(image_path):
            continue

        try:
            img = Image.open(image_path).convert('RGB')
            img = img.resize(image_size, Image.Resampling.LANCZOS)
            img_array = np.array(img).astype('float32') / 255.0

            images.append(img_array)

            stego_status = row['steganography_status']
            scannability_post_stego = row['scannability_post_stego']

            if not stego_status:
                labels.append(0)  # Safe
            elif stego_status and scannability_post_stego:
                labels.append(1)  # Suspicious
            else:
                labels.append(2)  # Malicious

        except:
            continue

    return np.array(images), np.array(labels)


# -------------------------------
# 2️⃣ Oversampling Function
# -------------------------------

def oversample_minority(images, labels, target_count=1000):

    images_0 = images[labels == 0]
    images_1 = images[labels == 1]
    images_2 = images[labels == 2]

    labels_0 = labels[labels == 0]
    labels_1 = labels[labels == 1]
    labels_2 = labels[labels == 2]

    print("\nBefore Oversampling:")
    print(pd.Series(labels).value_counts().sort_index())

    # Oversample class 2
    images_2_up, labels_2_up = resample(
        images_2,
        labels_2,
        replace=True,
        n_samples=target_count,
        random_state=42
    )

    images_balanced = np.concatenate([images_0, images_1, images_2_up])
    labels_balanced = np.concatenate([labels_0, labels_1, labels_2_up])

    print("\nAfter Oversampling:")
    print(pd.Series(labels_balanced).value_counts().sort_index())

    return images_balanced, labels_balanced


# -------------------------------
# 3️⃣ Improved CNN Model
# -------------------------------

def build_model(input_shape, num_classes):

    inputs = tf.keras.Input(shape=input_shape)

    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    # 🔥 Replace Flatten with GAP (critical improvement)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# -------------------------------
# 4️⃣ Main Pipeline
# -------------------------------

if __name__ == "__main__":

    DATA_DIRECTORY = 'upi_qr_stego_dataset_lsb'
    METADATA_FILE = os.path.join(DATA_DIRECTORY, 'metadata', 'dataset_metadata.csv')

    IMAGE_TARGET_SIZE = (128, 128)
    NUM_CLASSES = 3
    CLASS_NAMES = ["Safe", "Suspicious", "Malicious"]

    images, labels = load_and_label_dataset(DATA_DIRECTORY, METADATA_FILE, IMAGE_TARGET_SIZE)

    print(f"\nTotal Images Loaded: {len(images)}")

    # 🔥 Oversample class 2
    images, labels = oversample_minority(images, labels, target_count=1000)

    # Shuffle after oversampling
    indices = np.arange(len(images))
    np.random.shuffle(indices)
    images = images[indices]
    labels = labels[indices]

    # -------------------------------
    # Stratified Split
    # -------------------------------

    train_val_images, test_images, train_val_labels, test_labels = train_test_split(
        images, labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    train_images, val_images, train_labels, val_labels = train_test_split(
        train_val_images, train_val_labels,
        test_size=0.1,
        random_state=42,
        stratify=train_val_labels
    )

    print("\nTrain distribution:")
    print(pd.Series(train_labels).value_counts().sort_index())

    # -------------------------------
    # Build Model
    # -------------------------------

    input_shape = images.shape[1:]
    model = build_model(input_shape, NUM_CLASSES)
    model.summary()

    # -------------------------------
    # Callbacks
    # -------------------------------

    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    checkpoint = ModelCheckpoint(
        "best_model.h5",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=3,
        verbose=1
    )

    # -------------------------------
    # Training
    # -------------------------------

    history = model.fit(
        train_images, train_labels,
        epochs=50,
        batch_size=32,
        validation_data=(val_images, val_labels),
        callbacks=[early_stopping, checkpoint, reduce_lr],
        verbose=1
    )

    # -------------------------------
    # Test Evaluation
    # -------------------------------

    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
    print(f"\nTest Accuracy: {test_acc:.4f}")

    predictions = model.predict(test_images)
    predicted_classes = np.argmax(predictions, axis=1)

    print("\nClassification Report:\n")
    print(classification_report(test_labels, predicted_classes, target_names=CLASS_NAMES))

    cm = confusion_matrix(test_labels, predicted_classes)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.show()

    model.save("multiclass_steganography_detector_model.h5")
    print("\nModel saved successfully.")