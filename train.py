import sys
import os
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
import torch.nn.functional as F
from torchvision import transforms, datasets
from torchmetrics import Accuracy
from torch.utils.tensorboard import SummaryWriter
import hydra
from omegaconf import DictConfig
from tqdm import tqdm

from dataloader import get_dataloaders
from models import LSTMClassifier


@hydra.main(version_base=None, config_path="configs", config_name="config")
def run(args: DictConfig) -> None:
    # Fix seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # --------------
    #  Dataloaders
    # --------------

    #TODO confirm necessary cols?
    feature_cols = [
    "Pressure", "Angle", "GyroX", "GyroY", "GyroZ",
    "GyroX*GyroY*GyroZ",
    "SQRT(GyroX^2+GyroY^2+GyroZ^2)",
    "AccelX", "AccelY", "AccelZ",
    "AccelX*AccelY*AccelZ",
    "SQRT(AccelX^2+AccelY^2+AccelZ^2)",
    "VelocityX=(PositionXn-PositionXn-1)/Δt",
    "VelocityY=(PositionYn-PositionYn-1)/Δt",
    "VelocityZ=(PositionZn-PositionZn-1)/Δt",
    "SQRT(VelocityX^2+VelocityY^2+VelocityZ^2)",
    "PosX", "PosY", "PosZ",
    "SQRT(PosX^2+PosY^2+PosZ^2)"
    ]

    # Hyperparameters
    SEQ_LEN = 200
    BATCH_SIZE = 2
    HIDDEN_DIM = 64
    NUM_CLASSES = 2
    NUM_EPOCHS = 200
    LEARNING_RATE = 0.001
    TEST_RATIO = 0.15
    SAVE_EVERY_N_EPOCHS = 20

    # Save/Load
    SAVE_PATH = "saved_models"
    MODEL_NAME = "lstm_model.pth"
    LOAD_MODEL = False

    os.makedirs(SAVE_PATH, exist_ok=True)

    # Load data
    train_loader, test_loader = get_dataloaders(
        root_dir="./data",
        feature_cols=feature_cols,
        seq_len=SEQ_LEN,
        batch_size=BATCH_SIZE,
        test_ratio=TEST_RATIO
    )

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # --------------
    #     Model
    # --------------

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMClassifier(input_dim=len(feature_cols), hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES)
    model.to(device)

    if LOAD_MODEL:
        model.load_state_dict(torch.load(os.path.join(SAVE_PATH, MODEL_NAME)))
        print(f"Loaded model: {MODEL_NAME}")

    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    # --------------
    #   Training
    # --------------
    accuracy = Accuracy(task="multiclass", num_classes=args.num_classes).to(args.device)

    log_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    writer = SummaryWriter(log_dir=log_dir)

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        acc = correct / total
        print(f"[Epoch {epoch+1}/{NUM_EPOCHS}] Train Loss: {total_loss:.4f} | Train Acc: {acc:.4f}")

        # Evaluate on test set
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                outputs = model(x)
                preds = outputs.argmax(dim=1)
                test_correct += (preds == y).sum().item()
                test_total += y.size(0)

        if test_total == 0:
            print("Test set is empty, skipping evaluation.")
        else:
            test_acc = test_correct / test_total
            print(f"             → Test Accuracy: {test_acc:.4f}")

        # Save model
        if (epoch + 1) % SAVE_EVERY_N_EPOCHS == 0 or (epoch + 1) == NUM_EPOCHS:
            model_path = os.path.join(SAVE_PATH, f"{MODEL_NAME.replace('.pth', '')}_epoch{epoch+1}.pth")
            torch.save(model.state_dict(), model_path)
            print(f"Model saved at epoch {epoch+1} to {model_path}")

        #tensorBoard logging
        writer.add_scalar("Loss/train", total_loss / len(train_loader), epoch)
        writer.add_scalar("Accuracy/train", acc, epoch)
        if test_total > 0:
            test_loss = 0
            with torch.no_grad():
                for x, y in test_loader:
                    x, y = x.to(device), y.to(device)
                    outputs = model(x)
                    loss = criterion(outputs, y)
                    test_loss += loss.item()
            writer.add_scalar("Loss/test", test_loss / len(test_loader), epoch)
            writer.add_scalar("Accuracy/test", test_acc, epoch)

    writer.close()


if __name__ == "__main__":
    run()
