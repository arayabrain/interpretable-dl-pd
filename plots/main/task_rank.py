"""Classification accuracy per task with participant-level bootstrap 95% CIs (Fig. 3a).

Usage:
    python task_rank.py --model model.pth --config config.yaml --test-list test_recordings.csv

The whole test set is evaluated in one pass and the predictions are then grouped by task.
Batches are zero-padded to their longest segment and the model pools over the padding, so a
prediction depends slightly on the segments that share its batch. Evaluating each task on its
own would change the batches, and with them the accuracies.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

# This script lives in plots/main. Add the repository root to the import path so that
# dataloader.py and models/ can be imported, and use it to locate the data.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from models import LSTMClassifier
from models import LSTMAttentionClassifier
from models import BiLSTMAttentionClassifier
from models import TransformerClassifier
from models import LSTMCNNClassifier
from models import ConvBlockClassifier
from dataloader import get_dataloaders, load_test_list, parse_participant, parse_task

MODEL_CLASSES = {
    "LSTMClassifier": LSTMClassifier,
    "LSTMAttentionClassifier": LSTMAttentionClassifier,
    "BiLSTMAttentionClassifier": BiLSTMAttentionClassifier,
    "TransformerClassifier": TransformerClassifier,
    "LSTMCNNClassifier": LSTMCNNClassifier,
    "ConvBlockClassifier": ConvBlockClassifier,
}

# Segmentation used for the paper. The config saved with the paper's model does not contain
# these keys; if a config has them, its values are used instead.
PAPER_SEGMENTATION = {"min_len": 5, "max_len": 800, "pressure_threshold": 0}


def parse_args():
    parser = argparse.ArgumentParser(description="Classification accuracy per task with 95% CIs (Fig. 3a)")
    parser.add_argument("--model", required=True, help="model weights (.pth)")
    parser.add_argument("--config", required=True, help="config.yaml saved with the model")
    parser.add_argument("--data", default=os.path.join(REPO_ROOT, "data"), help="folder with the recordings")
    parser.add_argument("--test-list", help="CSV with the columns participant,task: the test recordings of the "
                                            "model, in evaluation order. Without it, a new random split is made")
    parser.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 4, 5, 6, 7, 8, 9])
    parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap iterations")
    parser.add_argument("--seed", type=int, default=0, help="random seed of the bootstrap")
    parser.add_argument("--out", default=os.path.join(SCRIPT_DIR, "task_rank_results"), help="output folder")
    return parser.parse_args()


def load_model(config, model_path, device):
    name = config["model"]
    if name not in MODEL_CLASSES:
        raise ValueError(f"Unknown MODEL: {name}")
    kwargs = dict(input_dim=len(config["features"]), hidden_dim=config["hid_dim"], num_classes=config["num_classes"])
    if name == "ConvBlockClassifier":
        kwargs.update(num_blocks=config["num_blocks"], p_drop=config["dropout"])
    model = MODEL_CLASSES[name](**kwargs)
    model.load_state_dict(torch.load(model_path, map_location=device))
    return model.to(device).eval()


def predict(model, loader, device):
    """Evaluate the whole test set once. Returns one row per segment."""
    correct = []
    with torch.no_grad():
        for x, y, _, pads in loader:
            outputs = model(x.to(device).float(), pads)
            correct.extend((outputs.argmax(dim=1).cpu() == y).tolist())
    paths = [sample[0] for sample in loader.dataset.samples]  # the test loader is not shuffled
    return pd.DataFrame({
        "task": [parse_task(p) for p in paths],
        "participant": ["{}{}".format(*parse_participant(p)) for p in paths],
        "correct": correct,
    })


def bootstrap_ci(df, n_boot, rng):
    """95% CI of the accuracy of one task, resampling its test participants with replacement.

    Segments of one participant are not independent, so participants are resampled and all
    segments of a drawn participant are kept together.
    """
    per_participant = df.groupby("participant")["correct"].agg(["sum", "count"]).to_numpy()
    draws = rng.integers(0, len(per_participant), size=(n_boot, len(per_participant)))
    n_correct, n_segments = per_participant[draws].sum(axis=1).T
    return np.percentile(n_correct / n_segments, [2.5, 97.5])


def summarise(predictions, tasks, n_boot, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for task in sorted(tasks):  # one generator, ascending tasks: the random numbers of the paper
        df = predictions[predictions["task"] == task]
        if df.empty:
            print(f"No test data for task {task}")
            continue
        low, high = bootstrap_ci(df, n_boot, rng)
        rows.append({
            "task": task, "accuracy": df["correct"].mean(), "ci_low": low, "ci_high": high,
            "n_segments": len(df), "n_participants": df["participant"].nunique(),
        })
    if not rows:
        raise SystemExit("No test data for any task: check --data, --tasks and the file names")
    return pd.DataFrame(rows)


def plot(results, path):
    df = results.sort_values("accuracy", ascending=False)
    errors = [df["accuracy"] - df["ci_low"], df["ci_high"] - df["accuracy"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar([f"task {t}" for t in df["task"]], df["accuracy"], yerr=errors, capsize=5)
    for i, (accuracy, high) in enumerate(zip(df["accuracy"], df["ci_high"])):
        ax.text(i, high + 0.01, f"{accuracy:.2f}", ha="center", va="bottom")
    ax.set(xlabel="Task", ylabel="Accuracy", title="Task Accuracies", ylim=(0, 1.05))
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    segmentation = {key: config.get(key, default) for key, default in PAPER_SEGMENTATION.items()}
    print(f"Segmentation: version={config['version']}, {segmentation}")
    if args.test_list is None:
        print("WARNING: no --test-list. The random split can contain recordings that the model was trained on, "
              "which makes the accuracies too high.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(config["seed"])
    model = load_model(config, args.model, device)
    _, test_loader = get_dataloaders(
        root_dir=args.data,
        feature_cols=config["features"],
        seq_len=config["seq_len"],
        batch_size=config["batch_size"],
        test_ratio=config["test_ratio"],
        tasks=args.tasks,
        version=config["version"],
        test_list=load_test_list(args.test_list) if args.test_list else None,
        **segmentation,
    )
    predictions = predict(model, test_loader, device)
    print(f"Test set: {predictions['correct'].sum()} of {len(predictions)} segments correct")
    results = summarise(predictions, args.tasks, args.n_boot, args.seed)
    print(results.round(4).to_string(index=False))

    os.makedirs(args.out, exist_ok=True)
    results.to_csv(os.path.join(args.out, "task_accuracies.csv"), index=False)
    plot(results, os.path.join(args.out, "task_accuracies_plot.tiff"))
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
