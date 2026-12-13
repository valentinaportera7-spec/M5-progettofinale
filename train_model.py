
import os
import json

import tensorflow as tf
import tensorflow_datasets as tfds

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==========================================
# 1. CONFIGURAZIONE
# ==========================================

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 8
EPOCHS = 5

SELECTED_CLASSES = [
    "apple_pie",
    "caesar_salad",
    "cheesecake",
    "french_fries",
    "hamburger",
    "hot_dog",
    "ice_cream",
    "pizza",
    "sushi",
    "waffles"
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ==========================================
# 2. PREPARAZIONE DATASET
# ==========================================


def load_dataset():

    print("Caricamento informazioni Food101...")

    builder = tfds.builder("food101")
    builder.download_and_prepare()

    class_names = builder.info.features["label"].names

    selected_ids = [
        class_names.index(name)
        for name in SELECTED_CLASSES
    ]

    print("Categorie selezionate:", SELECTED_CLASSES)

    def filter_classes(image, label):
        return tf.reduce_any(
            tf.equal(label, selected_ids)
        )

    def prepare_image(image, label):

        image = tf.image.resize(image, IMAGE_SIZE)
        image = preprocess_input(image)

        matches = tf.equal(label, selected_ids)

        new_label = tf.argmax(
            tf.cast(matches, tf.int32)
        )

        return image, new_label

    print("Caricamento immagini...")

    train_data = builder.as_dataset(
        split="train[:80%]",
        as_supervised=True
    )

    validation_data = builder.as_dataset(
        split="train[80%:]",
        as_supervised=True
    )

    train_data = train_data.filter(filter_classes)
    validation_data = validation_data.filter(filter_classes)

    train_data = train_data.map(
        prepare_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    validation_data = validation_data.map(
        prepare_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    train_data = train_data.shuffle(500)
    train_data = train_data.batch(BATCH_SIZE)
    train_data = train_data.prefetch(tf.data.AUTOTUNE)

    validation_data = validation_data.batch(BATCH_SIZE)
    validation_data = validation_data.prefetch(tf.data.AUTOTUNE)

    return train_data, validation_data


# ==========================================
# 3. CREAZIONE MODELLO
# ==========================================

def create_model():

    print("Caricamento MobileNetV2...")

    base_model = MobileNetV2(
        input_shape=(160, 160, 3),
        include_top=False,
        weights="imagenet"
    )

    # Congelamento della rete preaddestrata
    base_model.trainable = False

    inputs = layers.Input(shape=(160, 160, 3))

    features = base_model(inputs, training=False)

    features = layers.GlobalAveragePooling2D()(features)

    features = layers.Dropout(0.2)(features)

    outputs = layers.Dense(
        len(SELECTED_CLASSES),
        activation="softmax"
    )(features)

    model = Model(inputs, outputs)

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    return model


# ==========================================
# 4. ADDESTRAMENTO
# ==========================================

def train():

    train_data, validation_data = load_dataset()

    model = create_model()

    print("Inizio addestramento...")

    history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=EPOCHS
    )

    model_path = os.path.join(
        MODEL_DIR,
        "chefbot_model.keras"
    )

    model.save(model_path)

    # Salvataggio etichette
    labels_path = os.path.join(
        MODEL_DIR,
        "classes.json"
    )

    with open(labels_path, "w", encoding="utf-8") as file:
        json.dump(SELECTED_CLASSES, file, indent=4)

    # Salvataggio risultati
    history_path = os.path.join(
        RESULTS_DIR,
        "training_history.json"
    )

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history_data, file, indent=4)

    print("\nAddestramento completato!")
    print("Modello salvato:", model_path)
    print("Etichette salvate:", labels_path)
    print("Risultati salvati:", history_path)


# ==========================================
# 5. AVVIO
# ==========================================

if __name__ == "__main__":
    train()
