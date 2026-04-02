
import os, sys
from collections import defaultdict
from functools import partial
from termcolor import cprint
from glob import glob

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import hydra
from omegaconf import DictConfig

import pandas as pd

from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score

from dataloader import (
    collate_fn,
    split_dataset_all_zero_chunks,
    make_bucket_loader,
)

from kfold_train_val import get_participant_id, build_model, fit_scaler, make_dataset


@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    total_loss, total = 0.0, 0
    all_y_true, all_y_prob = [], []
    # os.makedirs("example_batches/eval", exist_ok=True)
    for ix, (x, y, _, pad) in enumerate(loader):
        # np.savez(f"example_batches/eval/{str(ix).zfill(3)}", **{"x": x.cpu().numpy(), "y": y.cpu().numpy()})
        x, y = x.to(device), y.to(device)
        if pad is not None:
            pad = pad.to(device)

        outputs = model(x, pad)
        loss = nn.CrossEntropyLoss()(outputs, y)
        
        total_loss += loss.item() * y.size(0)
        total += y.size(0)
        
        probs = torch.softmax(outputs, dim=1)[:, 1].detach()
        all_y_true.extend(y.cpu().numpy())
        all_y_prob.extend(probs.cpu().numpy())

    try:
        roc_auc = roc_auc_score(all_y_true, all_y_prob)
    except ValueError:
        roc_auc = 0.5
        
    brier = brier_score_loss(all_y_true, all_y_prob)
    avg_precision = average_precision_score(all_y_true, all_y_prob)

    return total_loss / total, roc_auc, brier, avg_precision

# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
# NOTE: Change this
SAVED_PATH = "outputs/2026-04-01_05-23-56"

@hydra.main(version_base=None, config_path=SAVED_PATH, config_name="config")
def run(args: DictConfig):

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_cols = list(args.features)

    N_FOLDS = args.n_folds
    TEST_RATIO = args.test_ratio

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
        
        model_path = glob(f"{os.path.join(args.save_path, args.train_name)}_fold{fold+1}_epoch*_best.pth")
        assert len(model_path) == 1, f"Expected exactly one model checkpoint for fold {fold+1}, found {len(model_path)} at {model_path}"
        model.load_state_dict(torch.load(model_path[0], map_location=device))


        results = {}

        (
            results["best_val_loss"],
            results["best_val_auc"],
            results["best_val_brier"],
            results["best_val_prec"],
        ) = evaluate(model, val_loader, device)
        (
            results["best_test_loss"],
            results["best_test_auc"],
            results["best_test_brier"],
            results["best_test_prec"],
        ) = evaluate(model, test_loader, device)

        summary.append({
            "fold": fold+1,
            **results
        })

    # -----------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------

    summary_path = os.path.join(
        SAVED_PATH,
        f"{args.train_name}_kfold_aux.csv"
    )

    df_summary = pd.DataFrame(summary)
    df_summary.to_csv(summary_path, index=False)

    print(f"\nSummary saved → {summary_path}")


if __name__ == "__main__":
    run()