"""
Recompute the attribution scores used for the paper's Fig. 2 and Fig. 3B-C (IG and Occlusion).

The model analyzed in the paper (ConvBlockClassifier_v1_256_epoch200) was trained and
evaluated with an earlier version of the code and an earlier export of the CSV files. The
current dataloader.py splits the files and the strokes differently, so running
analyze_features.py on data/ does not give the strokes and values of the paper. This script
instead loads the earlier code from the git history:

  - a6f3e9e: dataloader.py and models/ (file-level 85/15 train/test split with the seed of the
    config, preprocessing and scaling, and the model class)
  - dfd4a75: split_mountain_for_dataloader() (rising / horizontal / falling split of a stroke,
    with a 5-point moving average)

and reads the earlier CSV export, which must have the layout <data-dir>/CTL/*.csv and
<data-dir>/PD/*.csv (default <data-dir>: data_/ in the repository root). No model is trained.

Settings (same as the paper):
  - Test loader with batch size 32 in the original order; only correctly classified strokes.
  - Each stroke is attributed alone, with the zero padding of its batch. Time steps whose
    standardized pressure is 0 (padding) are removed before averaging over time.
  - IG: NoiseTunnel(IntegratedGradients), 10 samples, smoothgrad_sq, target = predicted class.
  - Occlusion: window (3, 1), stride (1, 1), baseline 0, target = predicted class, clipped at 0
    at each time step (the unclipped time average is also saved, for comparison).
  - Phases: the inverse-scaled pressure without its trailing zeros is split by the dfd4a75
    split_mountain_for_dataloader(). Strokes it cannot split are skipped, and so are empty phases.

File order: the earlier dataloader shuffles the files in the order glob() lists them, and that
order depends on the file system. On another machine (or after copying the folder) the
train/test split therefore changes. Run once with --write-file-order on the machine where the
paper's numbers were computed; the order is saved to <data-dir>/file_order.txt and used from
then on (copy it together with the CSV files). The script prints the number of test files,
test strokes and correct strokes; for the paper they are 120, 3,100 and 2,569.

Usage (from any directory):
  python plots/main/paper_attributions.py IG        --device cuda:0
  python plots/main/paper_attributions.py Occlusion --device cuda:0

Outputs (in --out-dir, default plots/main; *.npz is git-ignored):
  - paper_attributions_<method>.npz - every correctly classified test stroke: time-averaged
    attribution ("overall"; for Occlusion also "overall_signed", without the clipping), with
    "subject", "task", "label", "test_index", "padlen", "features", and the per-phase
    attribution ("rising" / "middle" / "falling", "*_signed", and "*_row" = row in "overall").
  - Fig2a_IG_phases.npz or Fig2b_Occlusion_phases.npz - the input of stat_test_barplot.py
    (|attribution| per phase and the "*_subjects" arrays).
  - Fig3Data/Fig3b_IG_tasks.npz or Fig3Data/Fig3c_Occlusion_tasks.npz - the input of
    plot_fig3.py ("overall" per task and the "task<N>_subjects" arrays).
All of them contain participant IDs: do not commit or share them.
"""
import argparse
import glob
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import types

import numpy as np
import pandas as pd
import torch
import yaml
from captum.attr import IntegratedGradients, NoiseTunnel, Occlusion

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LOADER_COMMIT = "a6f3e9e"  # dataloader.py and models/ used to train and evaluate the paper's model
PHASE_COMMIT = "dfd4a75"   # split_mountain_for_dataloader() used for the paper's stroke phases
PHASES = ["rising", "middle", "falling"]  # middle = horizontal phase
FIG2_NAMES = {"IG": "Fig2a_IG_phases.npz", "Occlusion": "Fig2b_Occlusion_phases.npz"}
FIG3_NAMES = {"IG": "Fig3b_IG_tasks.npz", "Occlusion": "Fig3c_Occlusion_tasks.npz"}

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
parser.add_argument("method", choices=["IG", "Occlusion"])
parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
parser.add_argument("--data-dir", default=os.path.join(REPO_ROOT, "data_"),
                    help="earlier CSV export with CTL/ and PD/ subfolders (default: data_/)")
parser.add_argument("--model", default="ConvBlockClassifier_v1_256_epoch200",
                    help="reads saved_models/<model>.pth and outputs/<model>/config.yaml")
parser.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
parser.add_argument("--seed", type=int, default=0, help="seed for the IG noise tunnel (paper: 0)")
parser.add_argument("--write-file-order", action="store_true",
                    help="save the current glob() order to <data-dir>/file_order.txt and use it")
args = parser.parse_args()


# ── Earlier code from the git history ─────────────────────────────────────────
def extract(commit, paths, dest):
    tar = subprocess.run(["git", "-C", REPO_ROOT, "archive", commit, *paths],
                         check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(dest)


tmp = tempfile.mkdtemp(prefix="paper_attributions_")
extract(LOADER_COMMIT, ["dataloader.py", "models"], os.path.join(tmp, "loader"))
extract(PHASE_COMMIT, ["dataloader.py"], os.path.join(tmp, "phase"))
sys.path.insert(0, os.path.join(tmp, "loader"))
import dataloader as old_dl  # noqa: E402  (a6f3e9e)
from models import ConvBlockClassifier  # noqa: E402  (a6f3e9e)

spec = importlib.util.spec_from_file_location("phase_dl", os.path.join(tmp, "phase", "dataloader.py"))
phase_dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase_dl)
shutil.rmtree(tmp, ignore_errors=True)

# ── Fixed file order ──────────────────────────────────────────────────────────
order_path = os.path.join(args.data_dir, "file_order.txt")
if args.write_file_order:
    with open(order_path, "w", encoding="utf-8") as f:
        for label in ["CTL", "PD"]:
            for p in glob.glob(os.path.join(args.data_dir, label, "*.csv")):
                f.write(f"{label}/{os.path.basename(p)}\n")
    print(f"saved the file order to {order_path}")
if os.path.exists(order_path):
    with open(order_path, encoding="utf-8") as f:
        order = [line.rstrip("\n") for line in f if line.strip()]

    def ordered_glob(pattern):
        found = glob.glob(pattern)
        label = os.path.basename(os.path.dirname(pattern))
        listed = [n.split("/", 1)[1] for n in order if n.split("/", 1)[0] == label]
        assert sorted(listed) == sorted(os.path.basename(p) for p in found), \
            f"{order_path} does not match the files in {os.path.dirname(pattern)}"
        return [os.path.join(os.path.dirname(pattern), n) for n in listed]

    old_dl.glob = types.SimpleNamespace(glob=ordered_glob)  # only used for listing the CSV files
    print(f"file order: {order_path}")
else:
    print("file order: as listed by the file system (no file_order.txt; see the docstring)")

# The earlier dataloader reads the same CSV files several times; keep them in memory.
_read_csv, _csv_cache = pd.read_csv, {}


def cached_read_csv(path, *a, **k):
    if a or k:
        return _read_csv(path, *a, **k)
    if path not in _csv_cache:
        _csv_cache[path] = _read_csv(path)
    return _csv_cache[path].copy()


pd.read_csv = cached_read_csv

# ── Data and model ────────────────────────────────────────────────────────────
cfg = yaml.safe_load(open(os.path.join(REPO_ROOT, "outputs", args.model, "config.yaml")))
feats = cfg["features"]
np.random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])
t0 = time.time()
_, test_loader = old_dl.get_dataloaders(root_dir=args.data_dir, feature_cols=feats, batch_size=32,
                                        test_ratio=0.15, tasks=cfg["tasks"], version=1,
                                        min_len=5, max_len=800)
samples = test_loader.dataset.samples
scaler = test_loader.dataset.scaler
print(f"test files {len(set(s[0] for s in samples))}, test strokes {len(samples)}, "
      f"load {time.time() - t0:.0f}s", flush=True)

device = torch.device(args.device)
model = ConvBlockClassifier(input_dim=len(feats), hidden_dim=cfg["hid_dim"], num_classes=2)
model.load_state_dict(torch.load(os.path.join(REPO_ROOT, "saved_models", f"{args.model}.pth"),
                                 map_location="cpu"))
model.to(device).eval()


def path2task(p):
    return int(os.path.basename(p).split("【")[-1].split("】")[0].replace("task", ""))


def path2subject(p):
    return os.path.basename(p).split("】")[1].split("_")[1]


def trailing_zeros(raw):
    """True for the trailing time steps with zero pressure (same as analyze_features.find_zero_pad)."""
    nz = ~np.isclose(raw, 0.0, atol=1e-5)
    if not nz.any():
        return np.ones(len(raw), bool)
    return np.arange(len(raw)) > np.where(nz)[0][-1]


def attribute(inp, target):
    """Return (attribution, unclipped attribution or None), each (time, features)."""
    if args.method == "IG":
        a = NoiseTunnel(IntegratedGradients(model)).attribute(
            inp, nt_samples=10, nt_type="smoothgrad_sq", target=target)
        return a.squeeze(0).detach().cpu().numpy(), None
    a = Occlusion(model).attribute(inp, strides=(1, 1), target=target, sliding_window_shapes=(3, 1),
                                   baselines=0, perturbations_per_eval=128)
    a = a.squeeze(0).detach().cpu().numpy()
    return np.clip(a, 0, None), a


# ── Attribution of every correctly classified test stroke ─────────────────────
torch.manual_seed(args.seed)
overall, overall_signed, subject, task, label, test_index, padlen = [], [], [], [], [], [], []
phase = {k: [] for k in PHASES}
phase_signed = {k: [] for k in PHASES}
phase_row = {k: [] for k in PHASES}
n_unsplit = 0
k = 0
for xb, yb in test_loader:
    xb = xb.to(device)
    with torch.no_grad():
        pred = model(xb).argmax(1).cpu()
    for i in range(len(yb)):
        idx = k + i
        if pred[i].item() != yb[i].item():
            continue
        inp = xb[i:i + 1]
        a, a_signed = attribute(inp, int(pred[i]))
        valid = (inp[0, :, 0] != 0).cpu().numpy()  # standardized pressure 0 = zero padding
        a = a[valid]
        a_signed = a_signed[valid] if a_signed is not None else None
        x = inp[0].cpu().numpy()[valid]
        row = len(overall)
        overall.append(a.mean(0))
        overall_signed.append(a_signed.mean(0) if a_signed is not None else np.full(a.shape[1], np.nan))
        f = samples[idx][0]
        subject.append(path2subject(f))
        task.append(path2task(f))
        label.append(int(yb[i]))
        test_index.append(idx)
        padlen.append(xb.shape[1])
        raw = scaler.inverse_transform(x)[:, 0]
        keep = ~trailing_zeros(raw)
        a2, p = a[keep], raw[keep]
        s2 = a_signed[keep] if a_signed is not None else None
        # float64: the moving average of the split adds float32 values to a Python float, which
        # numpy >= 2 keeps in float32 (numpy 1.x, used for the paper, promotes it to float64).
        # Passing float64 gives the paper's phases with either numpy version.
        seg = phase_dl.split_mountain_for_dataloader(p.astype(np.float64))
        if seg is None:
            n_unsplit += 1
            continue
        for key, (s, e) in zip(PHASES, seg):
            if e - s > 0:
                phase[key].append(a2[s:e].mean(0))
                phase_row[key].append(row)
                phase_signed[key].append(s2[s:e].mean(0) if s2 is not None else np.full(a.shape[1], np.nan))
    k += len(yb)
    if (k // 32) % 10 == 0:
        print(f"  {k}/{len(samples)} strokes, correct so far {len(overall)}, {time.time() - t0:.0f}s",
              flush=True)

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs(args.out_dir, exist_ok=True)
out = dict(overall=np.array(overall), overall_signed=np.array(overall_signed), subject=np.array(subject),
           task=np.array(task), label=np.array(label), test_index=np.array(test_index),
           padlen=np.array(padlen), features=np.array(feats))
for key in PHASES:
    out[key] = np.array(phase[key])
    out[f"{key}_signed"] = np.array(phase_signed[key])
    out[f"{key}_row"] = np.array(phase_row[key])
full_path = os.path.join(args.out_dir, f"paper_attributions_{args.method}.npz")
np.savez(full_path, **out)

# input of stat_test_barplot.py
fig2 = {key: np.abs(out[key]) for key in PHASES}
fig2.update({f"{key}_subjects": out["subject"][out[f"{key}_row"]] for key in PHASES})
fig2_path = os.path.join(args.out_dir, FIG2_NAMES[args.method])
np.savez(fig2_path, **fig2)

# input of plot_fig3.py
fig3 = {}
for t in sorted(set(task)):
    fig3[f"task{t}"] = out["overall"][out["task"] == t]
    fig3[f"task{t}_subjects"] = out["subject"][out["task"] == t]
fig3_dir = os.path.join(args.out_dir, "Fig3Data")
os.makedirs(fig3_dir, exist_ok=True)
fig3_path = os.path.join(fig3_dir, FIG3_NAMES[args.method])
np.savez(fig3_path, **fig3)

print(f"done: correct strokes {len(overall)} (participants {len(set(subject))}), "
      f"not split into phases {n_unsplit}, phase rows "
      + ", ".join(f"{key} {len(phase[key])}" for key in PHASES) + f", total {time.time() - t0:.0f}s")
print(f"saved {full_path}\nsaved {fig2_path}\nsaved {fig3_path}")
