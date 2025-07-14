import sys
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms, datasets
from torchmetrics import Accuracy
from torch.utils.tensorboard import SummaryWriter
import hydra
from omegaconf import DictConfig
from tqdm import tqdm

from models import MLPClassifier


@hydra.main(version_base=None, config_path="configs", config_name="config")
def run(args: DictConfig) -> None:
    # Fix seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # --------------
    #  Dataloaders
    # --------------
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Lambda(lambda x: x.view(-1))]
    )
    train_loader = torch.utils.data.DataLoader(
        datasets.MNIST("./data", train=True, transform=transform, download=True),
        batch_size=args.batch_size,
        shuffle=True,
    )
    test_loader = torch.utils.data.DataLoader(
        datasets.MNIST("./data", train=False, transform=transform, download=True),
        batch_size=args.batch_size,
        shuffle=False,
    )

    # --------------
    #     Model
    # --------------
    model = MLPClassifier(
        args.in_dim,
        args.num_classes,
        hid_dim=args.hid_dim,
        num_layers=args.num_layers,
    ).to(args.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # --------------
    #   Training
    # --------------
    accuracy = Accuracy(task="multiclass", num_classes=args.num_classes).to(args.device)

    log_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    writer = SummaryWriter(log_dir=log_dir)

    for epoch in range(args.epochs):
        train_loss, train_acc = [], []
        test_loss, test_acc = [], []

        model.train()
        for images, labels in tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{args.epochs} train"
        ):
            images, labels = images.to(args.device), labels.to(args.device)

            preds = model(images)

            loss = F.cross_entropy(preds, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss.append(loss.item())
            train_acc.append(accuracy(preds, labels).item())

        model.eval()
        for images, labels in tqdm(
            test_loader, desc=f"Epoch {epoch + 1}/{args.epochs} test"
        ):
            images, labels = images.to(args.device), labels.to(args.device)

            with torch.no_grad():
                preds = model(images)

                loss = F.cross_entropy(preds, labels)

            test_loss.append(loss.item())
            test_acc.append(accuracy(preds, labels).item())

        writer.add_scalar("Loss/train", np.mean(train_loss), epoch)
        writer.add_scalar("Loss/test", np.mean(test_loss), epoch)
        writer.add_scalar("Accuracy/train", np.mean(train_acc), epoch)
        writer.add_scalar("Accuracy/test", np.mean(test_acc), epoch)

    writer.close()


if __name__ == "__main__":
    run()
