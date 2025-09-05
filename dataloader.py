import torch
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
import glob
import os
import re
from sklearn.preprocessing import StandardScaler

class ZebraWritingDataset (Dataset):
    def __init__(self, samples, feature_cols, seq_len=None, normalize=True, scaler=None):
        self.samples = samples
        self.feature_cols = feature_cols
        self.seq_len = seq_len
        self.normalize = normalize
        self.scaler = scaler or (StandardScaler() if normalize else None)

        if self.normalize and self.scaler is None:
            self._fit_scaler()

    def _fit_scaler(self):
        all_data = []
        for path, *_ in self.samples:
            df = pd.read_csv(path)
            x = df[self.feature_cols].values
            all_data.append(x)
        all_data = np.vstack(all_data)
        self.scaler.fit(all_data)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        entry = self.samples[idx]
        if len(entry) == 2:
            path, label = entry
            start_idx = 0
        else:
            path, label, start_idx = entry

        df = pd.read_csv(path)
        x = df[self.feature_cols].values.astype(np.float32)

        if self.normalize:
            x = self.scaler.transform(x)

        if self.seq_len:
            if len(x) < self.seq_len:
                pad = np.zeros((self.seq_len - len(x), x.shape[1]))
                x = np.vstack([x, pad])
            else:
                x = x[start_idx:start_idx + self.seq_len]

        return torch.tensor(x, dtype=torch.float32), torch.tensor(label, dtype=torch.long), os.path.basename(path)

def split_dataset(root_dir, feature_cols, seq_len=200, normalize=True, test_ratio=0.2, seed=42, tasks=None):
    label_map = {"CTL": 0, "PD": 1}

    # first, collect files only (not samples)
    file_label_pairs = []
    for label_name in label_map:
        label_dir = os.path.join(root_dir, label_name)
        if os.path.isdir(label_dir):
            for f in glob.glob(os.path.join(label_dir, "*.csv")):
                #  filter tasks
                if tasks is not None:
                    m = re.search(r"【task(\d+)】", os.path.basename(f))
                    if not m or int(m.group(1)) not in tasks:
                        continue
                file_label_pairs.append((f, label_map[label_name]))

    #file-level splitting
    np.random.seed(seed)
    np.random.shuffle(file_label_pairs)
    test_size = int(len(file_label_pairs) * test_ratio)
    test_files = file_label_pairs[:test_size]
    train_files = file_label_pairs[test_size:]

    #TODO: temporary for debugging
    df_debug = pd.DataFrame({
        "train_files": [f for f, _ in train_files] + [""] * (len(test_files) - len(train_files)) if len(train_files) < len(test_files) else [f for f, _ in train_files],
        "test_files":  [f for f, _ in test_files]  + [""] * (len(train_files) - len(test_files)) if len(test_files) < len(train_files) else [f for f, _ in test_files],
    })
    df_debug.to_csv("train_test_split_debug.csv", index=False)

    # sequencingn after split
    def expand_sequences(file_list):
        sequences = []
        for f, label in file_list:
            df = pd.read_csv(f)
            x = df[feature_cols].values
            if seq_len is None or len(x) < seq_len:
                sequences.append((f, label))
            else:
                stride = seq_len // 2 #seq_len // 2 for 50% overlap
                for start in range(0, len(x) - seq_len + 1, stride):
                    sequences.append((f, label, start))
        return sequences

    train_samples = expand_sequences(train_files)
    test_samples = expand_sequences(test_files)

    #fit scaler only on train data
    scaler = None
    if normalize:
        all_train_data = []
        for path, _ in train_files:
            df = pd.read_csv(path)
            x = df[feature_cols].values
            all_train_data.append(x)
        all_train_data = np.vstack(all_train_data)
        scaler = StandardScaler().fit(all_train_data)

    train_dataset = ZebraWritingDataset(train_samples, feature_cols, seq_len, normalize, scaler)
    test_dataset = ZebraWritingDataset(test_samples, feature_cols, seq_len, normalize, scaler)

    return train_dataset, test_dataset

def get_dataloaders(root_dir, feature_cols, seq_len=200, batch_size=32, test_ratio=0.2, normalize=True, tasks=None):
    train_dataset, test_dataset = split_dataset(
        root_dir=root_dir,
        feature_cols=feature_cols,
        seq_len=seq_len,
        test_ratio=test_ratio,
        normalize=normalize,
        tasks=tasks
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
