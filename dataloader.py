import torch
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
import glob
import os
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
        for path, _ in self.samples:
            df = pd.read_csv(path)
            x = df[self.feature_cols].values
            all_data.append(x)
        all_data = np.vstack(all_data)
        self.scaler.fit(all_data)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        df = pd.read_csv(path)
        x = df[self.feature_cols].values.astype(np.float32)

        if self.normalize:
            x = self.scaler.transform(x)

        if self.seq_len:
            if len(x) < self.seq_len:
                pad = np.zeros((self.seq_len - len(x), x.shape[1]))
                x = np.vstack([x, pad])
            else:
                x = x[:self.seq_len]

        return torch.tensor(x, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

def split_dataset(root_dir, feature_cols, seq_len=200, normalize=True, test_ratio=0.2, seed=42):
    label_map = {"CTR": 0, "PD": 1}
    samples = []
    for label_name in os.listdir(root_dir):
        label_dir = os.path.join(root_dir, label_name)
        if os.path.isdir(label_dir):
            for f in glob.glob(os.path.join(label_dir, "*.csv")):
                samples.append((f, label_map[label_name]))

    np.random.seed(seed)
    np.random.shuffle(samples)

    test_size = int(len(samples) * test_ratio)
    test_samples = samples[:test_size]
    train_samples = samples[test_size:]

    scaler = None
    if normalize:
        all_train_data = []
        for path, _ in train_samples:
            df = pd.read_csv(path)
            x = df[feature_cols].values
            all_train_data.append(x)
        all_train_data = np.vstack(all_train_data)
        scaler = StandardScaler().fit(all_train_data)

    train_dataset = ZebraWritingDataset (train_samples, feature_cols, seq_len, normalize, scaler)
    test_dataset = ZebraWritingDataset (test_samples, feature_cols, seq_len, normalize, scaler)

    return train_dataset, test_dataset

def get_dataloaders(root_dir, feature_cols, seq_len=200, batch_size=32, test_ratio=0.2, normalize=True):
    train_dataset, test_dataset = split_dataset(
        root_dir=root_dir,
        feature_cols=feature_cols,
        seq_len=seq_len,
        test_ratio=test_ratio,
        normalize=normalize
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
