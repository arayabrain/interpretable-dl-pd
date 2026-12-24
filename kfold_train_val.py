"""
kfold_train_val.py

Training script for the Parkinson's Disease classifier using pen-sensor data.
 
Orchestrates k-fold cross-validation over participant-level splits to ensure
that no participant appears in both the training and validation/test sets.
 
Workflow overview:
1. Config values are loaded
2. Data discovery: All sequence samples are produced by
   function `dataloader.split_dataset_all_zero_chunks`
3. Participant-level split: samples are grouped by participant ID, then
   participants are stratified by class (PD / CTL) and shuffled before a
   fixed test set and N train/val folds are created.
4. K-fold loop: for each fold a fresh model is trained, the best
   checkpoint (by validation accuracy) and/or periodic checkpoints are saved,
   and both validation and test accuracy are reported.
5. Summary: fold results are aggregated and saved as a CSV.
"""

import os, sys
from datetime import datetime
from collections import defaultdict
from functools import partial
from termcolor import cprint

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import hydra
from omegaconf import DictConfig

import pandas as pd
from sklearn.preprocessing import StandardScaler

import wandb

from dataloader import (
    ZebraWritingDataset,
    collate_fn,
    split_dataset_all_zero_chunks,
    add_calc_features,
    feature_name_flexibility,
    PARTICIPANT_PATTERN,
    make_bucket_loader,
)

from models import (
    LSTMClassifier,
    LSTMAttentionClassifier,
    BiLSTMAttentionClassifier,
    TransformerClassifier,
    LSTMCNNClassifier,
    ConvBlockClassifier,
)


# ---------------------------------------------------------
# PARTICIPANT PARSER
# ---------------------------------------------------------

def get_participant_id(path):
    """Extract participant ID from a CSV file path.
    Participant IDs are embedded in the filename as ``PD<num>`` or
    ``CTL<num>`` (e.g. ``"PD07_task2.csv"`` → ``"PD7"``).
 
    Args:
        path (str): Full or relative path to a CSV file.
 
    Returns:
        str: Participant ID string (e.g. ``"PD7"`` or ``"CTL12"``).
    """
    fname = os.path.basename(path)
    m = PARTICIPANT_PATTERN.match(fname)
    if not m:
        raise ValueError(f"Cannot parse participant ID from {fname}")
    return f"{m.group(1)}{m.group(2)}"


# ---------------------------------------------------------
# MODEL BUILDER
# ---------------------------------------------------------

def build_model(MODEL, feature_cols, HIDDEN_DIM, NUM_CLASSES, P_DROP, args):
    """Instantiate a classifier model by name.
    Args:
        MODEL (str): Architecture name — must be one of the keys in
            ``MODEL_CLASSES``.
        feature_cols (list[str]): Input feature names; used to set ``input_dim``.
        HIDDEN_DIM (int): Hidden / channel dimensionality for recurrent / conv layers.
        NUM_CLASSES (int): Number of output classes (2 for PD vs CTL).
        P_DROP (float): Dropout probability.
        args (DictConfig): Full Hydra config, used for architecture-specific
            hyper-parameters.
 
    Returns:
        nn.Module: Randomly initialised model ready to be moved to a device.
 
    Raises:
        ValueError: If *MODEL* is not a recognised architecture name.
    """
    MODEL_CLASSES = {
        "LSTMClassifier": LSTMClassifier,
        "LSTMAttentionClassifier": LSTMAttentionClassifier,
        "BiLSTMAttentionClassifier": BiLSTMAttentionClassifier,
        "TransformerClassifier": TransformerClassifier,
        "LSTMCNNClassifier": LSTMCNNClassifier,
        "ConvBlockClassifier": ConvBlockClassifier,
    }

    if MODEL not in MODEL_CLASSES:
        raise ValueError(f"Unknown model {MODEL}")

    if MODEL == "ConvBlockClassifier":
        return MODEL_CLASSES[MODEL](
            input_dim=len(feature_cols),
            hidden_dim=HIDDEN_DIM,
            num_blocks=args.num_blocks,
            num_classes=NUM_CLASSES,
            p_drop=P_DROP,
            masked_pooling=args.masked_pooling,
        )

    return MODEL_CLASSES[MODEL](
        input_dim=len(feature_cols),
        hidden_dim=HIDDEN_DIM,
        num_classes=NUM_CLASSES,
    )


# ---------------------------------------------------------
# SCALER
# ---------------------------------------------------------

def fit_scaler(samples, feature_cols):
    """Fit a sklearn.preprocessing.StandardScaler on a set of samples.
    
    Args:
        samples (list[tuple]): sequence samples — each is
            ``(path, label, start_idx, end_idx)``.
        feature_cols (list[str]): Feature column names to include.

    Returns:
        StandardScaler: Fitted scaler ready to be passed to
            :class:`~dataloader.ZebraWritingDataset`.
    """
    all_data = []

    for path, _, start, end in samples:

        df = pd.read_csv(path)
        df = feature_name_flexibility(df)
        df = add_calc_features(df)

        x = df[feature_cols].values[start:end].astype(np.float32)
        all_data.append(x)

    scaler = StandardScaler().fit(np.vstack(all_data))
    return scaler


def make_dataset(samples, feature_cols, scaler, root_dir, augmentation):
    """Wrap sequence samples in a dataloader.ZebraWritingDataset class.
 
    Args:
        samples (list[tuple]): sequence ``(path, label, start, end)`` entries.
        feature_cols (list[str]): Feature column names.
        scaler (StandardScaler): Fitted scaler (from :func:`fit_scaler`).
        root_dir (str): Root data directory (stored in the dataset for reference).
        augmentation (bool): Whether to enable data augmentation at load time.
 
    Returns:
        :class:`~dataloader.ZebraWritingDataset`: Ready-to-use dataset object.
    """
    return ZebraWritingDataset(
        samples,
        feature_cols,
        normalize=True,
        scaler=scaler,
        data_dir=root_dir,
        augmentation=augmentation
    )


# ---------------------------------------------------------
# TRAIN / EVAL
# ---------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, device):
    """Run one full pass over the loader and update model weights.
 
    Args:
        model (nn.Module): The classifier to train.
        loader (DataLoader): Training data loader.
        optimizer (torch.optim.Optimizer): Gradient-based optimiser.
        criterion (nn.Module): Loss function.
        device (torch.device): Device to move tensors to.
 
    Returns:
        tuple[float, float]: ``(mean_loss, accuracy)`` over the whole epoch.
    """
    model.train()

    total_loss, correct, total = 0, 0, 0

    for ix, (x, y, _, pad) in enumerate(loader):
        # np.save(f"train_batches/{str(ix).zfill(3)}", x.cpu().numpy())
        # np.save("example", x.cpu().numpy())
        # sys.exit()
        x, y = x.to(device), y.to(device)
        if pad is not None:
            pad = pad.to(device)

        optimizer.zero_grad()

        outputs = model(x, pad)

        loss = criterion(outputs, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        correct += (outputs.argmax(1) == y).sum().item()
        total += y.size(0)
    # sys.exit()

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate the model on loader.
 
    Args:
        model (nn.Module): Model to evaluate (should already be on *device*).
        loader (DataLoader): Validation or test data loader.
        criterion (nn.Module): Loss function.
        device (torch.device): Device to move tensors to.
 
    Returns:
        tuple[float, float]: ``(mean_loss, accuracy)`` over the whole loader.
    """
    model.eval()

    total_loss, correct, total = 0, 0, 0

    for x, y, _, pad in loader:

        x, y = x.to(device), y.to(device)
        if pad is not None:
            pad = pad.to(device)

        outputs = model(x, pad)
        loss = criterion(outputs, y)

        total_loss += loss.item() * y.size(0)
        correct += (outputs.argmax(1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

@hydra.main(version_base=None, config_path="configs", config_name="config")
def run(args: DictConfig):
    """Top-level training routine. 
    This function implements the full participant-stratified k-fold
    cross-validation loop:
 
    1. Optionally init a Weights & Biases run for running and tracking sweeps.
    2. Discover all sequence samples from the dataset directory.
    3. Group samples by participant, then stratify into a fixed held-out test
       set plus N train/val folds.
    4. For each fold: build data loaders, train a fresh model, checkpoint the
       best validation model, and evaluate on the test set.
    5. Print and save a per-fold summary CSV.
 
    Args:
        args (DictConfig): Hydra config injected at call time.  See
            ``configs/config.yaml`` for available keys.
    """

    if args.use_wandb:
        wandb.init(
            project="zebra-writing",
            config=dict(args)
        )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    feature_cols = list(args.features)

    N_FOLDS = args.n_folds
    TEST_RATIO = args.test_ratio


    #log_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join("outputs", timestamp)
    model_dir = os.path.join(log_dir, "models")
    os.makedirs(model_dir, exist_ok=True)  

    debug_dir = os.path.join(log_dir, "debug_splits")
    os.makedirs(debug_dir, exist_ok=True)

    # Save config file
    from omegaconf import OmegaConf
    os.makedirs(log_dir, exist_ok=True)
    config_save_path = os.path.join(log_dir, "config.yaml")
    OmegaConf.save(config=args, f=config_save_path)

    print(f"Saved config → {config_save_path}")

    # -----------------------------------------------------
    # LOAD ALL SAMPLES
    # -----------------------------------------------------

    full_ds, _ = split_dataset_all_zero_chunks(
        root_dir=args.data_dir,
        feature_cols=feature_cols,
        normalize=False,
        test_ratio=0.0,
        tasks=args.tasks,
        version=args.version,
        min_len=args.min_len,
        max_len=None,
        seq_len=args.seq_len,
        segment_type=args.segment_type,
        data_dir=args.data_dir,
        pressure_threshold=args.pressure_threshold,
        augmentation=args.augmentation,
    )

    all_samples = full_ds.samples

    # -----------------------------------------------------
    # GROUP BY PARTICIPANT
    # -----------------------------------------------------

    participant_samples = defaultdict(list)

    for s in all_samples:
        pid = get_participant_id(s[0])
        participant_samples[pid].append(s)

    participants = sorted(participant_samples.keys())

    pd_participants = [p for p in participants if p.startswith("PD")]
    ctl_participants = [p for p in participants if p.startswith("CTL")]

    np.random.shuffle(pd_participants)
    np.random.shuffle(ctl_participants)

    

    # number of test participants per class
    n_test_pd = int(len(pd_participants) * TEST_RATIO)
    n_test_ctl = int(len(ctl_participants) * TEST_RATIO)

    test_participants = (
        pd_participants[:n_test_pd] +
        ctl_participants[:n_test_ctl]
    )

    trainval_participants = (
        pd_participants[n_test_pd:] +
        ctl_participants[n_test_ctl:]
    )

    if N_FOLDS == 1:
        pd_folds = [np.array([])]   # no val participants
        ctl_folds = [np.array([])]
    else:
        pd_folds = np.array_split(pd_participants[n_test_pd:], N_FOLDS)
        ctl_folds = np.array_split(ctl_participants[n_test_ctl:], N_FOLDS)

    print("\nTEST PARTICIPANTS")
    print("----------------")
    print(sorted(test_participants))

    test_samples = []
    trainval_samples = []

    for p in test_participants:
        test_samples.extend(participant_samples[p])

    for p in trainval_participants:
        trainval_samples.extend(participant_samples[p])

    pd.DataFrame({"test_participants": test_participants}).to_csv(
        os.path.join(debug_dir, "test_participants.csv"),
        index=False
    )

    print(f"\nTest samples: {len(test_samples)}")
    print(f"Train+Val samples: {len(trainval_samples)}")

    # -----------------------------------------------------
    # PREVIEW FOLD PARTICIPANTS
    # -----------------------------------------------------

    print("\nFOLD PARTICIPANT PREVIEW")
    print("-" * 40)

    for fold in range(N_FOLDS):

        val_participants = list(pd_folds[fold]) + list(ctl_folds[fold])

        pd_p = [p for p in val_participants if p.startswith("PD")]
        ctl_p = [p for p in val_participants if p.startswith("CTL")]

        print(
            f"Fold {fold+1}: "
            f"{len(val_participants)} participants "
            f"(PD={len(pd_p)}, CTL={len(ctl_p)})"
        )

        print("   ", sorted(val_participants))

    summary = []

    # -----------------------------------------------------
    # KFOLD LOOP
    # -----------------------------------------------------

    for fold in range(N_FOLDS):

        if N_FOLDS == 1:
            # special case: no validation fold, use test as validation
            train_participants = trainval_participants
            val_participants = test_participants
        else:
            val_participants = list(pd_folds[fold]) + list(ctl_folds[fold])
            train_participants = [
                p for p in trainval_participants if p not in val_participants
            ]

        train_samples = []
        val_samples = []

        for p in train_participants:
            train_samples.extend(participant_samples[p])

        for p in val_participants:
            val_samples.extend(participant_samples[p])

        train_p = sorted(set(get_participant_id(s[0]) for s in train_samples))
        val_p = sorted(set(get_participant_id(s[0]) for s in val_samples))

        print("\nTRAIN PARTICIPANTS")
        print(train_p)

        print("\nVAL PARTICIPANTS")
        print(val_p)

        pd.DataFrame({
            "train_participants": train_p + [""]*(max(len(train_p),len(val_p))-len(train_p)),
            "val_participants": val_p + [""]*(max(len(train_p),len(val_p))-len(val_p)),
        }).to_csv(
            os.path.join(debug_dir, f"fold{fold+1}_participants.csv"),
            index=False
        )

        scaler = fit_scaler(train_samples, feature_cols)

        train_ds = make_dataset(train_samples, feature_cols, scaler, args.data_dir, augmentation=args.augmentation)
        val_ds = make_dataset(val_samples, feature_cols, scaler, args.data_dir, augmentation=False)
        test_ds = make_dataset(test_samples, feature_cols, scaler, args.data_dir, augmentation=False)

        # Bucket batching of similar len sequences (padding improvement)
        collate_fn_ = partial(collate_fn, pad_type=args.pad_type)
        if args.bucket_batching:
            train_loader = make_bucket_loader(train_ds, args.batch_size, shuffle=True,  collate_fn=collate_fn_, seed=args.seed)
            val_loader   = make_bucket_loader(val_ds,   args.batch_size, shuffle=False, collate_fn=collate_fn_, seed=args.seed)
            test_loader  = make_bucket_loader(test_ds,  args.batch_size, shuffle=False, collate_fn=collate_fn_, seed=args.seed)
        else:
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  collate_fn=collate_fn_)
            val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn_)
            test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn_)
        model = build_model(
            args.model,
            feature_cols,
            args.hid_dim,
            args.num_classes,
            args.dropout,
            args
        ).to(device)

        optimizer = Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        criterion = nn.CrossEntropyLoss()

        best_val = -1
        best_model_path = None

        writer = SummaryWriter(os.path.join(log_dir, f"fold_{fold+1}"))

        for epoch in range(args.epochs):

            tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)

            print(
                f"Epoch {epoch+1}/{args.epochs} | "
                f"Train {tr_acc:.4f} | Val {val_acc:.4f}"
            )

            writer.add_scalar("Acc/train", tr_acc, epoch)
            writer.add_scalar("Acc/val", val_acc, epoch)
            writer.add_scalar("Loss/train", tr_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)

            if args.use_wandb:
                wandb.log({
                    "train_acc": tr_acc,
                    "val_acc": val_acc,
                    "train_loss": tr_loss,
                    "val_loss": val_loss,
                })

            # -------------------------------------------------
            # SAVE EVERY N
            # -------------------------------------------------
            if args.save_mode in ("every_n", "both") and (epoch + 1) % args.save_every_n == 0:

                every_n_path = os.path.join(
                    model_dir,
                    f"{args.train_name}_fold{fold+1}_epoch{epoch+1}.pth"
                )

                torch.save(model.state_dict(), every_n_path)

                print(f"[every_n] Saved checkpoint → {every_n_path}")

            # -------------------------------------------------
            # TRACK BEST VAL
            # -------------------------------------------------
            if val_acc > best_val:

                best_val = val_acc

                if args.save_mode in ("best", "both"):

                    if best_model_path and os.path.exists(best_model_path):
                        os.remove(best_model_path)

                    best_model_path = os.path.join(
                        model_dir,
                        f"{args.train_name}_fold{fold+1}_epoch{epoch+1}_best.pth"
                    )

                    torch.save(model.state_dict(), best_model_path)

                    print(f"[best] New best model → {best_model_path}")

        writer.close()
        if args.use_wandb:
            wandb.log({
                "final_val_acc": val_acc
            })

        results = {}

        # Latest (every_n) model; already in memory at end of training
        _, latest_test_acc = evaluate(model, test_loader, criterion, device)

        results["latest_val_acc"] = val_acc  # val_acc from last epoch
        results["latest_test_acc"] = latest_test_acc

        # Best val model; reload from checkpoint
        if best_model_path is not None:
            model.load_state_dict(torch.load(best_model_path, map_location=device))

            _, best_test_acc = evaluate(model, test_loader, criterion, device)

            results["best_val_acc"] = best_val
            results["best_test_acc"] = best_test_acc
        else:
            results["best_val_acc"] = None
            results["best_test_acc"] = None

        print(f"\nFold {fold+1}")
        print(f"  Latest model → Val: {results['latest_val_acc']:.4f} | Test: {results['latest_test_acc']:.4f}")

        if results["best_test_acc"] is not None:
            print(f"  Best model   → Val: {results['best_val_acc']:.4f} | Test: {results['best_test_acc']:.4f}")

        summary.append({
            "fold": fold+1,
            **results
        })

    # -----------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------

    val_scores = [s["best_val_acc"] for s in summary if s["best_val_acc"] is not None]
    test_scores = [s["best_test_acc"] for s in summary if s["best_test_acc"] is not None]

    for s in summary:
        latest_str = f"Latest → Val: {s['latest_val_acc']:.4f} | Test: {s['latest_test_acc']:.4f}"
        best_str = (
            f"Best → Val: {s['best_val_acc']:.4f} | Test: {s['best_test_acc']:.4f}"
            if s["best_val_acc"] is not None else "Best → N/A"
        )
        print(f"Fold {s['fold']} | {latest_str} | {best_str}")

    print("-"*40)

    summary_path = os.path.join(
        log_dir,
        f"{args.train_name}_kfold_summary.csv"
    )

    df_summary = pd.DataFrame(summary)
    df_summary.to_csv(summary_path, index=False)

    print(f"\nSummary saved → {summary_path}")


if __name__ == "__main__":
    run()