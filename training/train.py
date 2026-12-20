"""Train an MNIST CNN and log the run, best model, and test metrics to DagsHub."""

import csv
import math
import random
from pathlib import Path

import dagshub
import idx2numpy
import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split


REPO_OWNER = "txdoan-cpu"
REPO_NAME = "BNN_ESP32_FPGA"
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 5
TRAIN_RATIO = 0.9
SEED = 42
LOG_EVERY_N_STEPS = 50


class MNIST_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def find_mnist_files(project_root: Path) -> dict[str, Path]:
    filename_options = {
        "train_images": ("train-images.idx3-ubyte", "train-images-idx3-ubyte"),
        "train_labels": ("train-labels.idx1-ubyte", "train-labels-idx1-ubyte"),
        "test_images": ("t10k-images.idx3-ubyte", "t10k-images-idx3-ubyte"),
        "test_labels": ("t10k-labels.idx1-ubyte", "t10k-labels-idx1-ubyte"),
    }
    candidates = [project_root / "dataset" / "MNIST"]
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for filename in filename_options["train_images"]:
            candidates.extend(p.parent for p in kaggle_input.rglob(filename))

    for directory in candidates:
        found = {}
        for key, alternatives in filename_options.items():
            match = next((directory / name for name in alternatives
                          if (directory / name).is_file()), None)
            if match is None:
                break
            found[key] = match
        if len(found) == len(filename_options):
            return found
    raise FileNotFoundError(
        "MNIST IDX files were not found. Add a Kaggle Dataset containing the four "
        "uncompressed IDX files, or place them in dataset/MNIST. Filenames may use "
        "either a dot or hyphen before idx."
    )


def main():
    project_root = Path(__file__).resolve().parents[1]
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    mnist_files = find_mnist_files(project_root)
    train_images = idx2numpy.convert_from_file(str(mnist_files["train_images"]))
    train_labels = idx2numpy.convert_from_file(str(mnist_files["train_labels"]))
    test_images = idx2numpy.convert_from_file(str(mnist_files["test_images"]))
    test_labels = idx2numpy.convert_from_file(str(mnist_files["test_labels"]))

    x_train = torch.tensor(train_images, dtype=torch.float32).unsqueeze(1) / 255.0
    y_train = torch.tensor(train_labels, dtype=torch.long)
    x_test = torch.tensor(test_images, dtype=torch.float32).unsqueeze(1) / 255.0
    y_test = torch.tensor(test_labels, dtype=torch.long)

    full_train = TensorDataset(x_train, y_train)
    train_size = int(len(full_train) * TRAIN_RATIO)
    val_size = len(full_train) - train_size
    train_dataset, val_dataset = random_split(
        full_train,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED),
    )
    test_dataset = TensorDataset(x_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MNIST_CNN().to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5
    )

    best_model_path = project_root / "training" / "mnist_cnn_best.pth"
    results_path = project_root / "experiments" / "mnist_test_results.csv"
    best_val_accuracy = -1.0
    best_epoch = 0

    dagshub.init(repo_owner=REPO_OWNER, repo_name=REPO_NAME, mlflow=True)
    mlflow.set_experiment("MNIST-CNN")
    mlflow.start_run(run_name=f"mnist-cnn-{NUM_EPOCHS}-epochs")
    try:
        mlflow.log_params({
            "model": "MNIST_CNN",
            "dataset": "MNIST",
            "optimizer": "Adam",
            "learning_rate_initial": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "epochs": NUM_EPOCHS,
            "train_ratio": TRAIN_RATIO,
            "val_ratio": 1.0 - TRAIN_RATIO,
            "seed": SEED,
            "device": str(device),
            "pytorch_version": torch.__version__,
            "train_samples": len(train_dataset),
            "validation_samples": len(val_dataset),
            "test_samples": len(test_dataset),
            "step_log_interval": LOG_EVERY_N_STEPS,
        })

        global_step = 0
        for epoch in range(NUM_EPOCHS):
            lr_used = optimizer.param_groups[0]["lr"]
            model.train()
            train_loss_sum = 0.0
            train_correct = 0
            train_total = 0
            train_squared_error_sum = 0.0

            for batch_index, (images, labels) in enumerate(train_loader, start=1):
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = loss_function(outputs, labels)
                loss.backward()
                optimizer.step()

                count = labels.size(0)
                train_loss_sum += loss.item() * count
                batch_correct = (outputs.argmax(dim=1) == labels).sum().item()
                train_correct += batch_correct
                train_total += count
                probabilities = torch.softmax(outputs.detach(), dim=1)
                one_hot_labels = F.one_hot(labels, num_classes=10).float()
                train_squared_error_sum += ((probabilities - one_hot_labels) ** 2).sum().item()

                global_step += 1
                if global_step % LOG_EVERY_N_STEPS == 0 or batch_index == len(train_loader):
                    mlflow.log_metrics({
                        "train_loss_step": loss.item(),
                        "train_accuracy_step": 100.0 * batch_correct / count,
                        "learning_rate_step": lr_used,
                    }, step=global_step)

            train_loss = train_loss_sum / train_total
            train_accuracy = 100.0 * train_correct / train_total
            train_probability_rmse = math.sqrt(train_squared_error_sum / (train_total * 10))

            model.eval()
            val_loss_sum = 0.0
            val_correct = 0
            val_total = 0
            val_squared_error_sum = 0.0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = loss_function(outputs, labels)
                    count = labels.size(0)
                    val_loss_sum += loss.item() * count
                    val_correct += (outputs.argmax(dim=1) == labels).sum().item()
                    val_total += count
                    probabilities = torch.softmax(outputs, dim=1)
                    one_hot_labels = F.one_hot(labels, num_classes=10).float()
                    val_squared_error_sum += ((probabilities - one_hot_labels) ** 2).sum().item()

            val_loss = val_loss_sum / val_total
            val_accuracy = 100.0 * val_correct / val_total
            val_probability_rmse = math.sqrt(val_squared_error_sum / (val_total * 10))
            scheduler.step(val_loss)
            lr_next = optimizer.param_groups[0]["lr"]

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "train_probability_rmse": train_probability_rmse,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "val_probability_rmse": val_probability_rmse,
                "learning_rate_used": lr_used,
                "learning_rate_next": lr_next,
            }, step=epoch + 1)

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                best_epoch = epoch + 1
                torch.save(model.state_dict(), best_model_path)
                mlflow.log_metric("best_val_accuracy", best_val_accuracy, step=epoch + 1)

            print(
                f"Epoch {epoch + 1}/{NUM_EPOCHS} | "
                f"train loss {train_loss:.4f}, acc {train_accuracy:.2f}% | "
                f"val loss {val_loss:.4f}, acc {val_accuracy:.2f}% | "
                f"lr {lr_used:g} -> {lr_next:g}"
            )

        # Reload the checkpoint selected using validation data before final test.
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        model.eval()
        test_loss_sum = 0.0
        test_correct = 0
        test_total = 0
        test_squared_error_sum = 0.0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = loss_function(outputs, labels)
                count = labels.size(0)
                test_loss_sum += loss.item() * count
                test_correct += (outputs.argmax(dim=1) == labels).sum().item()
                test_total += count
                probabilities = torch.softmax(outputs, dim=1)
                one_hot_labels = F.one_hot(labels, num_classes=10).float()
                test_squared_error_sum += ((probabilities - one_hot_labels) ** 2).sum().item()

        test_loss = test_loss_sum / test_total
        test_accuracy = 100.0 * test_correct / test_total
        test_probability_rmse = math.sqrt(test_squared_error_sum / (test_total * 10))
        mlflow.log_params({"best_epoch": best_epoch})
        mlflow.log_metrics({
            "best_val_accuracy_final": best_val_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "test_probability_rmse": test_probability_rmse,
        })
        mlflow.log_artifact(str(best_model_path), artifact_path="best_model")

        results_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not results_path.exists()
        with results_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=[
                "run_id", "best_epoch", "best_val_accuracy", "test_loss", "test_accuracy",
                "test_probability_rmse",
            ])
            if write_header:
                writer.writeheader()
            writer.writerow({
                "run_id": mlflow.active_run().info.run_id,
                "best_epoch": best_epoch,
                "best_val_accuracy": f"{best_val_accuracy:.4f}",
                "test_loss": f"{test_loss:.6f}",
                "test_accuracy": f"{test_accuracy:.4f}",
                "test_probability_rmse": f"{test_probability_rmse:.6f}",
            })
        mlflow.log_artifact(str(results_path), artifact_path="test_results")

        print(f"Best epoch: {best_epoch}")
        print(f"Best validation accuracy: {best_val_accuracy:.2f}%")
        print(f"Test loss: {test_loss:.4f}; test accuracy: {test_accuracy:.2f}%")
        print(f"Best model saved at: {best_model_path}")
        print(f"Test results saved at: {results_path}")
    finally:
        if mlflow.active_run() is not None:
            mlflow.end_run()


if __name__ == "__main__":
    main()
