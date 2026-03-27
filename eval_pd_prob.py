# usage: python eval_pd_likelihood.py --config <model_config>.yaml --model <model>.pth
import os
import csv
import yaml
import argparse
import torch
import numpy as np

from dataloader import get_dataloaders
from models import (
    LSTMClassifier,
    LSTMAttentionClassifier,
    BiLSTMAttentionClassifier,
    TransformerClassifier,
    LSTMCNNClassifier,
    ConvBlockClassifier,
)

MODEL_CLASSES = {
    "LSTMClassifier": LSTMClassifier,
    "LSTMAttentionClassifier": LSTMAttentionClassifier,
    "BiLSTMAttentionClassifier": BiLSTMAttentionClassifier,
    "TransformerClassifier": TransformerClassifier,
    "LSTMCNNClassifier": LSTMCNNClassifier,
    "ConvBlockClassifier": ConvBlockClassifier,
}


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--model", required=True, help="Path to trained model .pth")
    parser.add_argument("--data", required=True, help="Path to eval data directory")
    args = parser.parse_args()

    eval_dir = args.data

    # Load config, data
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_cols = cfg["features"]

    _, test_loader = get_dataloaders(
        root_dir=eval_dir,
        feature_cols=feature_cols,
        batch_size=cfg["batch_size"],
        test_ratio=1, # use all data inside eval_data
        tasks=cfg["tasks"],
        version=cfg["version"],
        min_len=5,
        max_len=None,
        seq_len=cfg["seq_len"],
        segment_type=cfg["segment_type"],
    )

    print("Test samples:", len(test_loader.dataset))

    # Build model
    model_name = cfg["model"]
    if model_name not in MODEL_CLASSES:
        raise ValueError(f"Unknown model: {model_name}")

    if model_name == "ConvBlockClassifier":
        model = MODEL_CLASSES[model_name](
            input_dim=len(feature_cols),
            hidden_dim=cfg["hid_dim"],
            num_blocks=cfg["num_blocks"],
            num_classes=cfg["num_classes"],
            p_drop=cfg["dropout"],
        )
    else:
        model = MODEL_CLASSES[model_name](
            input_dim=len(feature_cols),
            hidden_dim=cfg["hid_dim"],
            num_classes=cfg["num_classes"],
        )

    model.to(device)

    # Load model
    if not os.path.exists(args.model):
        raise FileNotFoundError(args.model)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()

    print("Loaded model:", args.model)

    
    from collections import defaultdict

    file_probs = defaultdict(list)

    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for x, y, files in test_loader:
            x = x.to(device)
            y = y.to(device)

            outputs = model(x)
            probs = torch.softmax(outputs, dim=1)
            pd_probs = probs[:, 1]  # class 1, or PD

            preds = torch.argmax(probs, dim=1)

            # accumulate accuracy
            total_correct += (preds == y).sum().item()
            total_samples += y.size(0)

            for f, p in zip(files, pd_probs):
                file_probs[f].append(float(p))
    
    results = []
    for f, probs in file_probs.items():
        avg_p = np.mean(probs)
        results.append((f, round(avg_p, 3)))

    # compute avg accuracy
    avg_acc = total_correct / total_samples if total_samples > 0 else 0.0
    print(f"Average PD probability: {avg_acc:.4f}")

    # Save csv
    out_csv = os.path.basename(args.model).replace(".pth", "_pd_prob.csv")

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "PD_probability"])
        writer.writerow(["Average_PD_Probability:", round(avg_acc, 4)])
        writer.writerows(results)

    print("Saved:", out_csv)


if __name__ == "__main__":
    main()