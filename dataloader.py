import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
import numpy as np
import glob
import os
import re
from sklearn.preprocessing import StandardScaler

# Tasks to number of 'chunks' - for example task6-9 is sentence of 17 chars.
# Chunked via chunk-1 largest 0 pressure parts as split points

# TODO load from config!

TASK_CHUNKS = {
    1: 10,
    2: 10,
    4: 4,
    5: 5,
    6: 17,
    7: 17,
    8: 17,
    9: 17
}
SKIP_TASKS = {3, 10, 11, 12, 13, 14, 15}
MAX_ZERO_SEQ_LEN = 200 # for cutting long zero at end

class ZebraWritingDataset(Dataset):
    def __init__(self, samples, feature_cols, normalize=True, scaler=None):
        self.samples = samples
        self.feature_cols = feature_cols
        self.normalize = normalize
        self.scaler = scaler

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, start_idx, end_idx = self.samples[idx]
        df = pd.read_csv(path)
        x = df[self.feature_cols].values.astype(np.float32)
        if self.normalize and self.scaler is not None:
            x = self.scaler.transform(x)
        x = x[start_idx:end_idx]
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
            os.path.basename(path),
        )

def get_chunks_indices(pressure, num_chunks):
    zero_mask = (pressure == 0)
    zero_diff = np.diff(np.concatenate(([0], zero_mask.astype(int), [0])))
    starts = np.where(zero_diff == 1)[0]
    ends = np.where(zero_diff == -1)[0]

    valid = ends < len(pressure)
    starts = starts[valid]
    ends = ends[valid]

    zero_lengths = ends - starts
    num_splits = num_chunks - 1
    if len(zero_lengths) < num_splits:
        longest_idx = np.argsort(zero_lengths)[::-1]
    else:
        longest_idx = np.argsort(zero_lengths)[::-1][:num_splits]

    split_points = sorted(ends[longest_idx])
    split_points = [0] + split_points + [len(pressure)]

    # cut long zero at end of file
    last_chunk_start = split_points[-2]
    last_chunk_end = split_points[-1]
    last_chunk_pressure = pressure[last_chunk_start:last_chunk_end]
    zero_count = 0
    for i in range(len(last_chunk_pressure)-1, -1, -1):
        if last_chunk_pressure[i] == 0:
            zero_count += 1
        else:
            break
    if zero_count > MAX_ZERO_SEQ_LEN:
        split_points[-1] = last_chunk_end - zero_count + MAX_ZERO_SEQ_LEN

    return split_points


def split_dataset_by_chunks(root_dir, feature_cols, normalize=True, test_ratio=0.2):
    label_map = {"CTL": 0, "PD": 1}
    all_file_samples = []
    all_samples = []

    # collect files
    for label_name, label_id in label_map.items():
        label_dir = os.path.join(root_dir, label_name)
        if not os.path.isdir(label_dir):
            continue
        for f in glob.glob(os.path.join(label_dir, "*.csv")):
            basename = os.path.basename(f)
            m = re.search(r"task(\d+)", basename.lower())
            if not m:
                continue
            task = int(m.group(1))
            if task in SKIP_TASKS:
                continue
            all_file_samples.append((f, label_id, task))

    #split files
    np.random.shuffle(all_file_samples)
    split_idx = int(len(all_file_samples) * (1 - test_ratio))
    train_files = all_file_samples[:split_idx]
    test_files = all_file_samples[split_idx:]

    # DEBUG export file split CSV
    export_path = os.path.join(root_dir, "debug_dataloader_splits.csv")
    pd.DataFrame([
        {"split": "train", "file": f, "label": lbl, "task": task}
        for f, lbl, task in train_files
    ] + [
        {"split": "test", "file": f, "label": lbl, "task": task}
        for f, lbl, task in test_files
    ]).to_csv(export_path, index=False)

    def generate_chunk_samples(file_list):
        samples = []
        for f, label_id, task in file_list:
            num_chunks = TASK_CHUNKS.get(task, 1)
            df = pd.read_csv(f)
            if 'Pressure' not in df.columns:
                continue
            pressure = df['Pressure'].values
            split_points = get_chunks_indices(pressure, num_chunks)
            for i in range(len(split_points)-1):
                samples.append((f, label_id, split_points[i], split_points[i+1]))
        return samples

    train_samples = generate_chunk_samples(train_files)
    test_samples = generate_chunk_samples(test_files)

    #fit scaler on train only
    scaler = None
    if normalize:
        all_train_data = []
        for path, _, start, end in train_samples:
            df = pd.read_csv(path)
            x = df[feature_cols].values[start:end]
            all_train_data.append(x)
        all_train_data = np.vstack(all_train_data)
        scaler = StandardScaler().fit(all_train_data)

    train_dataset = ZebraWritingDataset(train_samples, feature_cols, normalize, scaler)
    test_dataset = ZebraWritingDataset(test_samples, feature_cols, normalize, scaler)
    return train_dataset, test_dataset

def collate_fn(batch):
    sequences, labels, file_names = zip(*batch)
    sequences_padded = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    labels = torch.tensor(labels, dtype=torch.long)
    return sequences_padded, labels, file_names

def get_dataloaders(root_dir, feature_cols, batch_size=32, normalize=True, test_ratio=0.2):
    train_dataset, test_dataset = split_dataset_by_chunks(
        root_dir, feature_cols, normalize, test_ratio=test_ratio
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    return train_loader, test_loader
