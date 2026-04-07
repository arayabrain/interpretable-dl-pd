import torch
from torch.utils.data import Dataset, DataLoader, BatchSampler, Sampler
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
import pandas as pd
import numpy as np
import glob
import os
import re
import random
from sklearn.preprocessing import StandardScaler


# for version 3 - 'chars' in tasks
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

MAX_ZERO_SEQ_LEN = 200 # cut long pressure=0 at end of file

# for v5 mountains
MIN_MOUNTAIN_LEN = 10


def jitter(x, sigma=0.03):
    noise = np.random.normal(0, sigma, x.shape)
    return x + noise

def scaling(x, sigma=0.1):
    factor = np.random.normal(1.0, sigma, (1, x.shape[1]))  # per feature
    return x * factor

def time_warp(x, sigma=0.1, knot=4):
    from scipy.interpolate import CubicSpline

    orig_steps = np.arange(x.shape[0])

    # random smooth curve
    random_warp = np.random.normal(loc=1.0, scale=sigma, size=(knot + 2,))
    warp_steps = np.linspace(0, x.shape[0] - 1, num=knot + 2)

    spline = CubicSpline(warp_steps, random_warp)
    warp_curve = spline(orig_steps)

    # cumulative to ensure monotonicity
    warped_steps = np.cumsum(warp_curve)
    warped_steps = (warped_steps / warped_steps[-1]) * (x.shape[0] - 1)

    # interpolate
    x_new = np.zeros_like(x)
    for i in range(x.shape[1]):
        x_new[:, i] = np.interp(orig_steps, warped_steps, x[:, i])

    return x_new

class ZebraWritingDataset(Dataset):
    def __init__(self, samples, feature_cols, normalize=True, scaler=None,
                 data_dir=None, augmentation=False):
        self.samples = samples
        self.feature_cols = feature_cols
        self.normalize = normalize
        self.scaler = scaler
        self.data_dir = data_dir

        self.augmentation = augmentation
        # probabilities for each augmentation
        self.aug_probs = {
                "jitter": 0.3,
                "scaling": 0.3,
                "time_warp": 0.3
            }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, start_idx, end_idx = self.samples[idx]

        df = pd.read_csv(path)
        df = feature_name_flexibility(df)
        df = add_calc_features(df)
        x = df[self.feature_cols].values.astype(np.float32)
        if self.normalize and self.scaler is not None:
            x = self.scaler.transform(x)
        x = x[start_idx:end_idx]

        # apply augmentation on train
        if self.augmentation:
            #print("Applying augmentation...")
            augs = []

            if np.random.rand() < self.aug_probs["jitter"]:
                augs.append("jitter")
            if np.random.rand() < self.aug_probs["scaling"]:
                augs.append("scaling")
            if np.random.rand() < self.aug_probs["time_warp"]:
                augs.append("time_warp")

            # randomly choose 1 or 2 max, prevent all augs
            np.random.shuffle(augs)
            augs = augs[:2]

            for aug in augs:
                if aug == "jitter":
                    x = jitter(x)
                elif aug == "scaling":
                    x = scaling(x)
                elif aug == "time_warp":
                    x = time_warp(x)
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
            os.path.basename(path),
        )

def feature_name_flexibility(df):
    rename_map = {}

    for col in df.columns:
        col_lower = col.lower()

        # Pressure
        if col_lower.startswith("press") and "max" not in col_lower:
            rename_map[col] = "Pressure"

        # Accel
        elif col_lower.startswith("accel"):
            if col_lower.endswith("x"):
                rename_map[col] = "AccelX"
            elif col_lower.endswith("y"):
                rename_map[col] = "AccelY"
            elif col_lower.endswith("z"):
                rename_map[col] = "AccelZ"

        # Gyro
        elif col_lower.startswith("gyro"):
            if col_lower.endswith("x"):
                rename_map[col] = "GyroX"
            elif col_lower.endswith("y"):
                rename_map[col] = "GyroY"
            elif col_lower.endswith("z"):
                rename_map[col] = "GyroZ"

    return df.rename(columns=rename_map)

def add_calc_features(df):
    # accel
    ax = df["AccelX"].values if "AccelX" in df.columns else None
    ay = df["AccelY"].values if "AccelY" in df.columns else None
    az = df["AccelZ"].values if "AccelZ" in df.columns else None

    if ax is not None and ay is not None:
        # 9 AccelX*AccelY
        df["AccelX_mul_AccelY"] = ax * ay
        # pairwise magnitudes
        df["AccelXY"] = np.sqrt(ax**2 + ay**2)

    if ay is not None and az is not None:
        # 10 AccelY*AccelZ
        df["AccelY_mul_AccelZ"] = ay * az
        df["AccelYZ"] = np.sqrt(ay**2 + az**2)

    if az is not None and ax is not None:
        # 11 AccelZ*AccelX
        df["AccelZ_mul_AccelX"] = az * ax
        df["AccelXZ"] = np.sqrt(ax**2 + az**2)

    if ax is not None and ay is not None and az is not None:
        # 12 AccelX*AccelY*AccelZ
        df["AccelXYZ_mul"] = ax * ay * az
        # 13 SQRT(AX^2 + AY^2 + AZ^2)
        df["AccelXYZ"] = np.sqrt(ax**2 + ay**2 + az**2)

    # gyro
    gx = df["GyroX"].values if "GyroX" in df.columns else None
    gy = df["GyroY"].values if "GyroY" in df.columns else None
    gz = df["GyroZ"].values if "GyroZ" in df.columns else None

    if gx is not None and gy is not None:
        # 14 GyroX*GyroY
        df["GyroX_mul_GyroY"] = gx * gy
        # pairwise magnitudes
        df["GyroXY"] = np.sqrt(gx**2 + gy**2)

    if gy is not None and gz is not None:
        # 15 GyroY*GyroZ
        df["GyroY_mul_GyroZ"] = gy * gz
        df["GyroYZ"] = np.sqrt(gy**2 + gz**2)

    if gz is not None and gx is not None:
        # 16 GyroZ*GyroX
        df["GyroZ_mul_GyroX"] = gz * gx
        df["GyroXZ"] = np.sqrt(gx**2 + gz**2)

    if gx is not None and gy is not None and gz is not None:
        # 17 GyroX*GyroY*GyroZ
        df["GyroXYZ_mul"] = gx * gy * gz
        # 18 SQRT(GX^2 + GY^2 + GZ^2)
        df["GyroXYZ"] = np.sqrt(gx**2 + gy**2 + gz**2)

    return df

def find_chunks_v1(pressure, min_len=None, max_zero_seq_len=200, pressure_threshold=15.0):
    # cut at pressure = 0, include zeros
    chunks = []
    i, n = 0, len(pressure)
    while i < n and pressure[i] <= pressure_threshold:
        i += 1
    while i < n:
        start = i
        while i < n and pressure[i] > pressure_threshold:
            i += 1
        while i < n and pressure[i] <= pressure_threshold:
            i += 1
        end = i

        # if last chunk or end of file, trim long zero
        if end == n:
            zero_count = 0
            for j in range(end-1, start-1, -1):
                if pressure[j] == 0:
                    zero_count += 1
                else:
                    break
            if zero_count > max_zero_seq_len:
                end -= (zero_count - max_zero_seq_len)

        if min_len is None or (end - start) >= min_len:
            chunks.append((start, end))
    return chunks

def find_chunks_v2(pressure, min_len=None, pressure_threshold=15.0):
    # cut at pressure = 0, skip zeros
    chunks = []
    i, n = 0, len(pressure)
    while i < n and pressure[i] == 0:
        i += 1
    while i < n:
        start = i
        while i < n and pressure[i] != 0:
            i += 1
        end = i
        if min_len is None or (end - start) >= min_len:
            chunks.append((start, end))
        while i < n and pressure[i] == 0:
            i += 1
    return chunks

def get_chunks_indices(pressure, num_chunks, pressure_threshold=15.0):
    # cut by largest zero sequences, unique n per task (represents chars)
    zero_mask = (pressure <= pressure_threshold)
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

    # cut long zero at end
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

def compute_task_chunks(task, file_basename):
    # for v3, return chunk count (# of chars)
    if task not in (6,7,8,9):
        return {1:10, 2:10, 4:4, 5:5}.get(task, 1)

    m = re.match(r"(PD|CTL)(\d+)", file_basename)

    if not m:
        return 10  # default
    file_num = int(m.group(2))

    if 1 <= file_num <= 12:
        return 17
    else:
        return 10

def moving_average(x, w):
    out = np.empty(len(x), dtype=float) # create arr, same length as input pressure data
    cumsum = 0.0 # running sum of averaging window
    for i, v in enumerate(x):
        cumsum += v
        out[i] = cumsum / min(i + 1, w)
        if i >= w: 
            cumsum -= x[i - w]
    return out

def split_mountain_for_dataloader(pressure):
    n = len(pressure)
    if n < 5:
        return None

    # apply MA5 smoothing
    fma5 = moving_average(x=pressure, w=5) 

    # end of rising sequence (FMA5t > 0)
    rising_end = n
    for t in range(1, n):
        if fma5[t] < fma5[t - 1]:
            rising_end = t
            break

    # scan backwards on RAW pressure, find start of falling sequence
    falling_start = n
    for t in range(n - 1, 0, -1):
        if pressure[t] < pressure[t - 1]:
            falling_start = t
            break

    # prevent overlap due to MA vs raw calc inconsistency
    if falling_start <= rising_end:
        return None

    rising  = (0, rising_end)
    middle  = (rising_end, falling_start)
    falling = (falling_start, n)

    return rising, middle, falling

def extract_mountains_indices(pressure, min_len=MIN_MOUNTAIN_LEN):
    # inside csv, group "mountains" (example: [(start,end), (start,end)...])
    mountains = []
    in_mountain = False
    start_idx = 0
    for i, p in enumerate(pressure):
        if not in_mountain and p > 0:
            in_mountain = True
            # include preceding zero (start of mountain where pressure = 0)
            j = i - 1
            start_idx = i
            while j >= 0 and pressure[j] == 0:
                start_idx = j
                j -= 1
        elif in_mountain and p == 0:
            end_idx = i
            if end_idx - start_idx >= min_len:
                mountains.append((start_idx, end_idx))
            in_mountain = False

    if in_mountain:
        end_idx = len(pressure)
        if end_idx - start_idx >= min_len:
            mountains.append((start_idx, end_idx))
    return mountains


def split_dataset_all_zero_chunks(root_dir, feature_cols, normalize=True, test_ratio=0.2, tasks=None,
                                  version=1, min_len=None, max_len=None, seq_len=200, segment_type="rising",
                                  data_dir=None, pressure_threshold=15.0, augmentation=False):
    # v1: include zeros
    # v2: skip zeros
    # v3: task-specific largest zero split
    # v4: fixed seqlen (200 default)
    # v5: rising/middle/falling (set one in config)
    assert version in (1, 2, 3, 4, 5), "version must be 1,2,3,4,5"
    if tasks is not None:
        tasks = set(int(t) for t in tasks)

    label_map = {"CTL": 0, "PD": 1}
    all_file_samples = []

    # search data folder for all csvs, decide class based on filename
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if not file.lower().endswith(".csv"):
                continue

            basename = file
            f = os.path.join(root, file)

            # determine class from fname
            if basename.startswith("PD"):
                label_id = label_map["PD"]
            elif basename.startswith("CTL"):
                label_id = label_map["CTL"]
            else:
                continue # skip if no PD, CTL head

            # detect task
            m = re.search(r"task\s*(\d+)", basename.lower())
            if not m:
                continue
            task = int(m.group(1))
            if tasks is not None and task not in tasks:
                continue

            all_file_samples.append((f, label_id, task))

    # split, files level
    np.random.shuffle(all_file_samples)
    split_idx = int(len(all_file_samples) * (1 - test_ratio))
    train_files = all_file_samples[:split_idx]
    test_files = all_file_samples[split_idx:]

    def generate_chunk_samples(file_list):
        samples = []
        for f, label_id, task in file_list:
            df = pd.read_csv(f)
            df = feature_name_flexibility(df)

            pressure = df["Pressure"].values

            if version == 1:
                chunks = find_chunks_v1(pressure, min_len,pressure_threshold=pressure_threshold)
            elif version == 2:
                chunks = find_chunks_v2(pressure, min_len,pressure_threshold=pressure_threshold)
            elif version == 3:
                num_chunks = compute_task_chunks(task, os.path.basename(f))
                split_points = get_chunks_indices(pressure, num_chunks,pressure_threshold=pressure_threshold)
                chunks = [(split_points[i], split_points[i + 1]) for i in range(len(split_points) - 1)]
            elif version == 4:
                x = df[feature_cols].values
                if len(x) < seq_len:
                    chunks = [(0, len(x))]
                else:
                    stride = seq_len // 2
                    chunks = [(i, i + seq_len) for i in range(0, len(x) - seq_len + 1, stride)]
            else:
                mountains = extract_mountains_indices(pressure,pressure_threshold=pressure_threshold)
                for start, end in mountains:
                    mountain_pressure = pressure[start:end]
                    result = split_mountain_for_dataloader(mountain_pressure)
                    if result is None:
                        continue
                    rising, middle, falling = result
                    seg_map = {"rising": rising, "middle": middle, "falling": falling}
                    seg_start, seg_end = seg_map[segment_type]
                    seg_start_global = max(0, start + seg_start - 1)
                    seg_end_global = min(len(pressure), start + seg_end + 1)
                    samples.append((f, label_id, seg_start_global, seg_end_global))
                continue  # skip splitting for v5

            # apply max_len splitting (skip for v4)
            final_chunks = []
            if version not in (4, 5):
                for s, e in chunks:
                    length = e - s
                    if max_len is not None and length > max_len:
                        for i in range(s, e, max_len):
                            sub_end = min(i + max_len, e)
                            if min_len is None or (sub_end - i) >= min_len:
                                final_chunks.append((i, sub_end))
                    else:
                        if min_len is None or length >= min_len:
                            final_chunks.append((s, e))
                samples.extend([(f, label_id, s, e) for s, e in final_chunks])
            else:
                samples.extend([(f, label_id, s, e) for s, e in chunks]) if version == 4 else None
        return samples

    train_samples = generate_chunk_samples(train_files)
    test_samples = generate_chunk_samples(test_files)

    #fit scaler on train only
    scaler = None
    if normalize and len(train_samples) > 0:
        all_train_data = []
        for path, _, start, end in train_samples:
            df = pd.read_csv(path)
            df = feature_name_flexibility(df)
            df = add_calc_features(df)
            x = df[feature_cols].values[start:end]
            all_train_data.append(x)
        if len(all_train_data) > 0:
            all_train_data = np.vstack(all_train_data)
            scaler = StandardScaler().fit(all_train_data)

    train_dataset = ZebraWritingDataset(train_samples, feature_cols, normalize, scaler,
                                        data_dir=root_dir, augmentation=augmentation)
    test_dataset = ZebraWritingDataset(test_samples, feature_cols, normalize, scaler,
                                       data_dir=root_dir, augmentation=False)
    return train_dataset, test_dataset

def pad_replicate(sequences):
    """_summary_
    Args:
        sequences (list[torch.Tensor (seq_len, features)]): _description_
    Returns:
        sequences_padded (batch, seq_len, features): _description_
        pads (batch, seq_len): 1 where padding, 0 where data
    """
    max_length = max(seq.shape[0] for seq in sequences)
    
    sequences_padded, pads = [], []
    for seq in sequences:
        pad_len = max_length - seq.shape[0]
        pad = torch.zeros(max_length, dtype=torch.float32)
        if pad_len > 0:
            seq = F.pad(seq.T, (0, max_length - seq.shape[0]), "replicate").T
            pad[-pad_len:] = 1.0
        sequences_padded.append(seq)
        pads.append(pad)
        
    return torch.stack(sequences_padded), torch.stack(pads)

def collate_fn(batch, pad_type="zero"):
    sequences, labels, file_names = zip(*batch)
    if pad_type == "replicate":
        # Final value padding
        sequences_padded, pads = pad_replicate(sequences)
    elif pad_type == "zero":
        # Zero padding
        sequences_padded = pad_sequence(sequences, batch_first=True, padding_value=0.0)
        pads = None
    else:
        raise ValueError(f"Unknown pad_type: {pad_type}")
    labels = torch.tensor(labels, dtype=torch.long)
    return sequences_padded, labels, file_names, pads

def get_dataloaders(root_dir, feature_cols, batch_size=32, normalize=True, test_ratio=0.2, tasks=[],
                    version=1, min_len=None, max_len=None, seq_len=200, segment_type="rising", pressure_threshold=15.0, augmentation=False):
    train_dataset, test_dataset = split_dataset_all_zero_chunks(
        root_dir, feature_cols, normalize, test_ratio=test_ratio, tasks=tasks,
        version=version, min_len=min_len, max_len=max_len, seq_len=seq_len, segment_type=segment_type,
        data_dir=root_dir, pressure_threshold=pressure_threshold, augmentation=augmentation
    )
    # Only build train_loader if there are training samples (for eval purposes)
    if len(train_dataset) > 0:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    else:
        train_loader = None
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    return train_loader, test_loader


class BucketBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=True, noise=0.5, seed=0):
        # dataset.samples から系列長を事前に計算して保持
        self.lengths = [s[3] - s[2] for s in dataset.samples]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.noise = noise
        self.rng = random.Random(seed)

    def __iter__(self):
        indices = list(range(len(self.lengths)))
        
        if self.shuffle:
            # 1. 呼び出される（エポックが始まる）たびに異なるノイズを付与してソート
            noisy_lengths = [l + self.rng.gauss(0, l * self.noise) for l in self.lengths]
            sorted_indices = sorted(indices, key=lambda i: noisy_lengths[i])
            
            # 2. バッチサイズごとにインデックスを分割（ここで似た長さ同士がまとまる）
            batches = [
                sorted_indices[i : i + self.batch_size] 
                for i in range(0, len(sorted_indices), self.batch_size)
            ]
            
            # 3. バッチ自体の順番をシャッフル（短い系列→長い系列の固定順序を防ぐ）
            self.rng.shuffle(batches)
            
            return iter(batches)
            
        else:
            # 評価時(shuffle=False)はノイズなし・完全な長さ順でバッチ化
            sorted_indices = sorted(indices, key=lambda i: self.lengths[i])
            batches = [
                sorted_indices[i : i + self.batch_size] 
                for i in range(0, len(sorted_indices), self.batch_size)
            ]
            return iter(batches)

    def __len__(self):
        # 総バッチ数を返す
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

def make_bucket_loader(dataset, batch_size, shuffle, collate_fn, noise=0.5, seed=0):
    # PyTorch組み込みのBatchSamplerの代わりに、カスタムしたBucketBatchSamplerを使う
    batch_sampler = BucketBatchSampler(dataset, batch_size, shuffle, noise, seed)
    return DataLoader(dataset, batch_sampler=batch_sampler, collate_fn=collate_fn)