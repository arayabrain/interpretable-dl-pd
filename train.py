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
import yaml

from dataloader import get_dataloaders
from models import LSTMClassifier
from models import LSTMAttentionClassifier
from models import BiLSTMAttentionClassifier
from models import TransformerClassifier
from models import LSTMCNNClassifier
from models import ConvBlockClassifier


@hydra.main(version_base=None, config_path="configs", config_name="config")
def run(args: DictConfig) -> None:
    # Fix seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # --------------
    #  Dataloaders
    # --------------

    feature_cols = args.features
    tasks = args.tasks
    version = args.version
    segment_type = args.segment_type

    # Hyperparameters
    SEQ_LEN = args.seq_len
    BATCH_SIZE = args.batch_size
    HIDDEN_DIM = args.hid_dim
    P_DROP = args.dropout
    NUM_CLASSES = args.num_classes
    NUM_EPOCHS = args.epochs
    LEARNING_RATE = args.lr
    TEST_RATIO = args.test_ratio

    SAVE_MODE = args.save_mode
    SAVE_EVERY_N = args.save_every_n

    SAVE_PATH = args.save_path
    MODEL_NAME = args.train_name + ".pth"
    LOAD_MODEL = args.load_model
    MODEL = args.model

    os.makedirs(SAVE_PATH, exist_ok=True)

    # Load data
    train_loader, test_loader = get_dataloaders(
        root_dir=args.data_dir,
        feature_cols=feature_cols,
        batch_size=BATCH_SIZE,
        test_ratio=TEST_RATIO,
        tasks=tasks,
        version=version,
        min_len=5, # limit sequence size
        max_len=None,
        seq_len=SEQ_LEN,
        segment_type=segment_type,
    )

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # --------------
    #     Model
    # --------------

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    MODEL_CLASSES = {
        "LSTMClassifier": LSTMClassifier,
        "LSTMAttentionClassifier": LSTMAttentionClassifier,
        "BiLSTMAttentionClassifier": BiLSTMAttentionClassifier,
        "TransformerClassifier": TransformerClassifier,
        "LSTMCNNClassifier": LSTMCNNClassifier,
        "ConvBlockClassifier": ConvBlockClassifier,
    }

    # Instantiate the model
    if MODEL in MODEL_CLASSES:
        if MODEL == "ConvBlockClassifier":
            num_blocks = args.num_blocks
            model = MODEL_CLASSES[MODEL](
                input_dim=len(feature_cols),
                hidden_dim=HIDDEN_DIM,
                num_blocks=num_blocks,
                num_classes=NUM_CLASSES,
                p_drop=P_DROP #incl dropout
            )
        else:
            model = MODEL_CLASSES[MODEL](
                input_dim=len(feature_cols),
                hidden_dim=HIDDEN_DIM,
                num_classes=NUM_CLASSES
            )
    else:
        raise ValueError(f"Unknown MODEL: {MODEL}")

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

    best_test_acc = 0.0
    best_model_path = None

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.size(0) #
            preds = outputs.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        avg_loss = total_loss / total
        acc = correct / total
        print(f"[Epoch {epoch+1}/{NUM_EPOCHS}] Train Loss: {avg_loss:.4f} | Train Acc: {acc:.4f}")

        # Evaluate on test set
        model.eval()
        test_correct = 0
        test_total = 0
        test_loss = 0
        with torch.no_grad():
            for x, y, _ in test_loader:
                x, y = x.to(device), y.to(device)
                outputs = model(x)
                loss = criterion(outputs, y)
                test_loss += loss.item()
                preds = outputs.argmax(dim=1)
                test_correct += (preds == y).sum().item()
                test_total += y.size(0)

        if test_total == 0:
            print("Test set is empty, skipping evaluation.")
            test_acc = 0.0
        else:
            test_acc = test_correct / test_total
            print(f"             → Test Accuracy: {test_acc:.4f}")

        # Save model
        if SAVE_MODE in ("every_n", "both") and (epoch + 1) % SAVE_EVERY_N == 0:
            every_n_path = os.path.join(SAVE_PATH, f"{MODEL_NAME.replace('.pth','')}_epoch{epoch+1}.pth")
            torch.save(model.state_dict(), every_n_path)
            print(f"[every_n] Saved checkpoint → {every_n_path}")

        if SAVE_MODE in ("best", "both") and test_acc > best_test_acc:
            best_test_acc = test_acc
            if best_model_path and os.path.exists(best_model_path):
                os.remove(best_model_path)
            best_model_path = os.path.join(SAVE_PATH, f"{MODEL_NAME.replace('.pth','')}_epoch{epoch+1}_best.pth")
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model saved: {best_model_path}")

        #tensorBoard logging
        writer.add_scalar("Loss/train", avg_loss, epoch)
        writer.add_scalar("Accuracy/train", acc, epoch)
        if test_total > 0:
            test_loss = 0
            with torch.no_grad():
                for x, y, _ in test_loader:
                    x, y = x.to(device), y.to(device)
                    outputs = model(x)
                    loss = criterion(outputs, y)
                    test_loss += loss.item() * y.size(0) #
            avg_test_loss = test_loss / test_total
            writer.add_scalar("Loss/test", avg_test_loss, epoch)
            writer.add_scalar("Accuracy/test", test_acc, epoch)

    writer.close()


if __name__ == "__main__":
    run()