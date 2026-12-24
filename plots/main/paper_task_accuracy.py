"""
Recompute the paper's accuracy per task with 95% confidence intervals (Fig. 3A).

task_rank.py uses the current dataloader.py, which does not read the CSV export of the paper and
splits the files and the strokes differently, so it does not give the numbers of the paper.
This script loads the earlier code from the git history (a6f3e9e: dataloader.py and models/) and
reads the earlier CSV export, which must have the layout <data-dir>/CTL/*.csv and
<data-dir>/PD/*.csv (default <data-dir>: data_/ in the repository root). No model is trained.

Accuracy: the whole test set is classified in its original order with batch size 32, and the
correct strokes are then counted per task. Do not build one loader per task: strokes are
zero-padded to the longest stroke of their batch and the model averages over the padding, so
other batches change some predictions (e.g. Task 5: 0.67 instead of 0.73).

95% CI: percentile bootstrap over participants. For each task, the participants with a test
recording of that task are resampled with replacement (2,000 iterations, seed 0), and the
accuracy is computed over all strokes of the resampled participants.

File order: the train/test split depends on the order in which the files are listed. The order
used for the paper is read from <data-dir>/file_order.txt (see paper_attributions.py); without
this file the split changes on another machine. For the paper the script must print
120 test files, 3,100 test strokes and 2,569 correct strokes.

Usage (from any directory):
  python plots/main/paper_task_accuracy.py --device cuda:0

Outputs (in --out-dir, default plots/main/task_rank_results; no participant IDs):
  - paper_task_accuracy.csv        - accuracy, 95% CI, strokes and participants per task
  - Fig3a_task_accuracy_ci.png/pdf - bar plot
"""
import argparse
import glob
import io
import os
import subprocess
import sys
import tarfile
import tempfile
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
LOADER_COMMIT = "a6f3e9e"  # dataloader.py and models/ used to train and evaluate the paper's model

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
parser.add_argument("--data-dir", default=os.path.join(REPO_ROOT, "data_"),
                    help="earlier CSV export with CTL/ and PD/ subfolders (default: data_/)")
parser.add_argument("--model", default="ConvBlockClassifier_v1_256_epoch200",
                    help="reads saved_models/<model>.pth and outputs/<model>/config.yaml")
parser.add_argument("--out-dir", default=os.path.join(SCRIPT_DIR, "task_rank_results"))
parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap iterations (paper: 2000)")
parser.add_argument("--seed", type=int, default=0, help="bootstrap seed (paper: 0)")
args = parser.parse_args()

# ── Earlier code from the git history ─────────────────────────────────────────
with tempfile.TemporaryDirectory(prefix="paper_task_accuracy_") as tmp:
    tar = subprocess.run(["git", "-C", REPO_ROOT, "archive", LOADER_COMMIT, "dataloader.py", "models"],
                         check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(tmp)
    sys.path.insert(0, tmp)
    import dataloader as old_dl
    from models import ConvBlockClassifier
    sys.path.remove(tmp)

# ── Fixed file order ──────────────────────────────────────────────────────────
order_path = os.path.join(args.data_dir, "file_order.txt")
if os.path.exists(order_path):
    with open(order_path, encoding="utf-8") as f:
        order = [line.rstrip("\n") for line in f if line.strip()]

    def ordered_glob(pattern):
        folder = os.path.dirname(pattern)
        listed = [n.split("/", 1)[1] for n in order if n.split("/", 1)[0] == os.path.basename(folder)]
        assert sorted(listed) == sorted(os.path.basename(p) for p in glob.glob(pattern)), \
            f"{order_path} does not match the files in {folder}"
        return [os.path.join(folder, n) for n in listed]

    old_dl.glob = types.SimpleNamespace(glob=ordered_glob)  # only used for listing the CSV files
else:
    print("WARNING: no file_order.txt; the test set may differ from the paper (see the docstring)")

# The earlier dataloader reads the same CSV files several times; keep them in memory.
_read_csv, _csv_cache = pd.read_csv, {}


def cached_read_csv(path):
    if path not in _csv_cache:
        _csv_cache[path] = _read_csv(path)
    return _csv_cache[path].copy()


old_dl.pd = types.SimpleNamespace(read_csv=cached_read_csv)

# ── Classify the whole test set (batch size 32, original order) ───────────────
with open(os.path.join(REPO_ROOT, "outputs", args.model, "config.yaml"), encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
np.random.seed(cfg["seed"])
_, test_loader = old_dl.get_dataloaders(root_dir=args.data_dir, feature_cols=cfg["features"], batch_size=32,
                                        test_ratio=0.15, tasks=cfg["tasks"], version=1,
                                        min_len=5, max_len=800)
model = ConvBlockClassifier(input_dim=len(cfg["features"]), hidden_dim=cfg["hid_dim"], num_classes=2)
model.load_state_dict(torch.load(os.path.join(REPO_ROOT, "saved_models", f"{args.model}.pth"),
                                 map_location="cpu"))
model.to(args.device).eval()

correct = []
with torch.no_grad():
    for x, y in test_loader:
        correct.append((model(x.to(args.device)).argmax(1).cpu() == y).numpy())
correct = np.concatenate(correct)

files = [os.path.basename(s[0]) for s in test_loader.dataset.samples]  # 【..】_<ID>_..._【task<n>】.csv
task = np.array([int(f.split("【")[-1].split("】")[0].replace("task", "")) for f in files])
subject = np.array([f.split("】")[1].split("_")[1] for f in files])
print(f"test files {len(set(files))}, test strokes {len(correct)}, correct strokes {correct.sum()} "
      f"({correct.mean():.1%})")

# ── Accuracy per task with a participant-level bootstrap CI ───────────────────
rng = np.random.default_rng(args.seed)
rows = []
for k in np.unique(task):  # ascending task number: keeps the random numbers of the paper
    m = task == k
    subs = np.unique(subject[m])
    n_correct = np.array([correct[m & (subject == s)].sum() for s in subs])
    n_strokes = np.array([(m & (subject == s)).sum() for s in subs])
    boot = []
    for _ in range(args.n_boot):
        i = rng.integers(0, len(subs), len(subs))
        boot.append(n_correct[i].sum() / n_strokes[i].sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    n_pd = sum(s.startswith("PD") for s in subs)
    rows.append(dict(task=int(k), accuracy=correct[m].mean(), ci_low=lo, ci_high=hi, strokes=int(m.sum()),
                     participants=len(subs), participants_PD=n_pd, participants_HC=len(subs) - n_pd))
df = pd.DataFrame(rows).sort_values("accuracy", ascending=False).reset_index(drop=True)
print(df.round(3).to_string(index=False))

os.makedirs(args.out_dir, exist_ok=True)
df.to_csv(os.path.join(args.out_dir, "paper_task_accuracy.csv"), index=False)

# ── Plot ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"]})
fig, ax = plt.subplots(figsize=(4.4, 4.0))
x = np.arange(len(df))
ax.bar(x, df["accuracy"], color="tab:blue", width=0.8)
ax.errorbar(x, df["accuracy"], yerr=[df["accuracy"] - df["ci_low"], df["ci_high"] - df["accuracy"]],
            fmt="none", ecolor="black", elinewidth=1, capsize=3)
for xi, acc, hi in zip(x, df["accuracy"], df["ci_high"]):
    ax.text(xi, hi + 0.015, f"{acc:.2f}", ha="center", va="bottom", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels([f"task {k}" for k in df["task"]], rotation=45, ha="right", rotation_mode="anchor")
ax.set_ylim(0, 1.05)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.set_ylabel("Accuracy", fontsize=12)
ax.set_xlabel("Task", fontsize=12)
ax.set_title("Task Accuracies", fontsize=12)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(args.out_dir, f"Fig3a_task_accuracy_ci.{ext}"), dpi=300)
print(f"saved the results to {args.out_dir}")
