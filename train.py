
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

os.makedirs("outputs", exist_ok=True)


# 1. Load and preprocess dataset
def load_data():
    (x_train, y_train), (x_test, y_test) = (
        keras.datasets.fashion_mnist.load_data()
    )

    x_train = (x_train / 255.0).astype("float32")
    x_test = (x_test / 255.0).astype("float32")

    x_train = x_train[..., np.newaxis]
    x_test = x_test[..., np.newaxis]

    print("Training data:", x_train.shape)
    print("Testing data:", x_test.shape)

    return (x_train, y_train), (x_test, y_test)


# 2. Build CNN model
def build_model():
    model = keras.Sequential([
        layers.Input(shape=(28, 28, 1)),

        layers.Conv2D(32, (3, 3), activation="relu",
                      padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu",
                      padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dropout(0.4),

        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# 3. Plot training history
def plot_history(history):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    ax[0].plot(history.history["accuracy"], label="Training")
    ax[0].plot(history.history["val_accuracy"], label="Validation")
    ax[0].set_title("Model Accuracy")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Accuracy")
    ax[0].legend()

    ax[1].plot(history.history["loss"], label="Training")
    ax[1].plot(history.history["val_loss"], label="Validation")
    ax[1].set_title("Model Loss")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Loss")
    ax[1].legend()

    plt.tight_layout()
    plt.savefig("outputs/training_curves.png")
    plt.close()


# 4. Evaluate model
def evaluate_model(model, x_test, y_test):
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)

    predictions = model.predict(x_test, verbose=0)
    y_pred = np.argmax(predictions, axis=1)

    print("\nTest Loss:", round(loss, 4))
    print("Test Accuracy:", round(accuracy * 100, 2), "%")

    report = classification_report(
        y_test,
        y_pred,
        target_names=CLASS_NAMES
    )

    print("\nClassification Report:\n")
    print(report)

    with open("outputs/classification_report.txt", "w") as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    # Misclassified images
    wrong = np.where(y_pred != y_test)[0][:10]

    if len(wrong) > 0:
        plt.figure(figsize=(12, 5))

        for i, index in enumerate(wrong):
            plt.subplot(2, 5, i + 1)
            plt.imshow(x_test[index].squeeze(), cmap="gray")
            plt.title(
                f"True: {CLASS_NAMES[y_test[index]]}\n"
                f"Pred: {CLASS_NAMES[y_pred[index]]}",
                fontsize=8
            )
            plt.axis("off")

        plt.tight_layout()
        plt.savefig("outputs/misclassified.png")
        plt.close()


# 5. Main execution
def main():
    (x_train, y_train), (x_test, y_test) = load_data()

    model = build_model()
    model.summary()

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=20,
        batch_size=128,
        callbacks=[early_stopping]
    )

    plot_history(history)

    evaluate_model(model, x_test, y_test)

    model.save("fashion_cnn.keras")

    print("\nModel saved successfully!")


if __name__ == "__main__":
    main()
