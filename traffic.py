import cv2
import numpy as np
import os
import sys
import tensorflow as tf

from sklearn.model_selection import train_test_split

EPOCHS = 10
IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43
TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) not in [2, 3]:
        sys.exit("Usage: python traffic.py data_directory [model.h5]")

    # Get image arrays and labels for all image files
    images, labels = load_data(sys.argv[1])

    # Split data into training and testing sets
    labels = tf.keras.utils.to_categorical(labels)
    x_train, x_test, y_train, y_test = train_test_split(
        np.array(images), np.array(labels), test_size=TEST_SIZE
    )

    # Get a compiled neural network
    model = get_model()

    # Fit model on training data
    model.fit(x_train, y_train, epochs=EPOCHS)

    # Evaluate neural network performance
    model.evaluate(x_test,  y_test, verbose=2)

    # Save model to file
    if len(sys.argv) == 3:
        filename = sys.argv[2]
        model.save(filename)
        print(f"Model saved to {filename}.")


def load_data(data_dir):
    """
    Load image data from directory `data_dir`.

    Return (images, labels) where:
      - images: list of numpy arrays shaped (IMG_WIDTH, IMG_HEIGHT, 3)
      - labels: list of ints (0..NUM_CATEGORIES-1)
    """
    images = []
    labels = []

    # Iterate over category folders 0..NUM_CATEGORIES-1
    for label in range(NUM_CATEGORIES):
        cat_dir = os.path.join(data_dir, str(label))
        if not os.path.isdir(cat_dir):
            # If a category folder is missing, skip gracefully
            continue

        for filename in os.listdir(cat_dir):
            path = os.path.join(cat_dir, filename)

            # Skip non-files (e.g., subdirs)
            if not os.path.isfile(path):
                continue

            # Read image (BGR), skip unreadable files
            img = cv2.imread(path)
            if img is None:
                continue

            # Resize to target size
            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)

            # Convert to RGB and scale to [0,1] float32
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype("float32") / 255.0

            images.append(img)
            labels.append(label)

    return images, labels


def get_model():
    """
    Returns a compiled CNN model with input shape (IMG_WIDTH, IMG_HEIGHT, 3)
    and output of NUM_CATEGORIES softmax units.
    """
    model = tf.keras.models.Sequential([
        tf.keras.layers.InputLayer(input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)),

        # Block 1
        tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Block 2
        tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),

        tf.keras.layers.Dense(NUM_CATEGORIES, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    main()
