"""
dataloader.py

Data loading pipeline for the pen-sensor dataset used to
classify Parkinson's Disease (PD) vs. healthy control (CTL) participants from
handwriting time-series.
 
High-level flow:
1. Walk a directory of per-task CSV files, infer participant class (PD / CTL) and
   task number from file names
2. Slice each file into semantically meaningful sub-sequences ("chunks") using one
   of five versioned strategies (v1–v5), set in config file
3. Fit a StandardScaler (train split only), then normalise both splits
4. Optionally apply on-the-fly data augmentation (jitter, scaling, time-warp) during
   training to improve generalisation.
5. Return PyTorch Dataset / DataLoader objects ready for training.
 
Sequencing versions:
v1 – Keep zero-pressure rows; split on consecutive zeros (includes inter-stroke gaps).
v2 – Skip zero-pressure rows; each non-zero run becomes one chunk.
v3 – Task-aware split: divide file into exactly N chunks using the N-1 longest
     zero-sequences (N represents the number of characters written in that task).
v4 – Fixed-length sliding window of `seq_len` rows with 50 % stride overlap.
v5 – "Mountain" decomposition: each pen-down event is treated as a pressure
     mountain (rise → plateau → fall) and only one phase is kept per sample.
"""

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


# Maps task ID → expected number of characters (only used in v3 chunking).
# Tasks 6-9 are handled separately because character count depends on
# participant number (early participants wrote 17-character strings).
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

# Trim long pressure=0 segments at the end of files at length of 200
MAX_ZERO_SEQ_LEN = 200

# Minimum number of rows required for a "mountain" segment to be included (v5).
MIN_MOUNTAIN_LEN = 10


# Participant ID at the start of a file name, after an optional numbering prefix:
# "CTL1_SMP_..._【task2】.csv" or "【31】_CTL1_SMP_..._【task2】.csv"
PARTICIPANT_PATTERN = re.compile(r"(?:【\d+】_?)?(PD|CTL)(\d+)")


def parse_participant(path):
    """Read class and participant number from a CSV file name.

    Args:
        path (str): Path or file name of a recording.

    Returns:
        tuple[str, int] | None: e.g. ``("PD", 7)``, or ``None`` if the name does not
            start with a participant ID.
    """
    m = PARTICIPANT_PATTERN.match(os.path.basename(path))
    return (m.group(1), int(m.group(2))) if m else None


def parse_task(path):
    """Read the task number from a CSV file name (``None`` if there is none)."""
    m = re.search(r"task\s*(\d+)", os.path.basename(path).lower())
    return int(m.group(1)) if m else None


# Augmentation helpers: jitter, scaling, time warp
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
    """PyTorch Dataset for the pen-sensor writing data.
 
    Each sample is a time-series segment extracted from one CSV
    file, together with a binary label (0 = CTL, 1 = PD).
 
    Args:
        samples (list[tuple]): Each entry is ``(path, label, start_idx, end_idx)``
            where *path* is the CSV file path, *label* is 0/1, and the indices
            define the row slice to load from that file.
        feature_cols (list[str]): Column names to include as input features.
        normalize (bool): If True, apply the fitted *scaler* to the raw values.
        scaler (StandardScaler | None): Fitted scaler (should be fit on training
            data only and shared with the validation/test sets).
        data_dir (str | None): Root directory of the dataset.
        augmentation (bool): If True, randomly apply jitter / scaling / time-warp
            augmentation at item load time.
    """
 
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
        """Load, normalise, and optionally augment one time-series segment.
 
        Returns:
            tuple:
                - x (torch.Tensor): Float32 tensor of shape (T, F).
                - label (torch.Tensor): Scalar int64 class label.
                - filename (str): Base filename of the source CSV (useful for
                  debugging / per-file evaluation).
        """
        path, label, start_idx, end_idx = self.samples[idx]

        # Load raw CSV and standardise column names / add derived features
        df = pd.read_csv(path)
        df = feature_name_flexibility(df) # normalise inconsistent column names
        df = add_calc_features(df)        # append magnitude / product features
        
        x = df[self.feature_cols].values.astype(np.float32)
        
        # Apply scaler
        if self.normalize and self.scaler is not None:
            x = self.scaler.transform(x)
        x = x[start_idx:end_idx]

        # Apply augmentation on train
        if self.augmentation:
            augs = []

            if np.random.rand() < self.aug_probs["jitter"]:
                augs.append("jitter")
            if np.random.rand() < self.aug_probs["scaling"]:
                augs.append("scaling")
            if np.random.rand() < self.aug_probs["time_warp"]:
                augs.append("time_warp")

            # Randomly choose 1 or 2 max, prevent all augmentations from applying at once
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
    """Different recording sessions / devices may use slightly different column
    headers (e.g. "pressure", "Pressure", "Press").  This function maps them
    all to a consistent set.
 
    Canonical names produced:
        Pressure, AccelX, AccelY, AccelZ, GyroX, GyroY, GyroZ

    A column is left alone if its canonical name is already in the table, or if it is
    a derived feature (e.g. "AccelX*AccelY*AccelZ", "AccelXY"). Renaming those would
    create several columns with the same name.
 
    Args:
        df (pd.DataFrame): Raw DataFrame loaded from a CSV file.
 
    Returns:
        pd.DataFrame: DataFrame with renamed columns (in-place modification via
            ``pd.DataFrame.rename``; original df is not mutated).
    """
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

    rename_map = {
        col: name for col, name in rename_map.items()
        if name not in df.columns and not is_derived_column(col)
    }
    return df.rename(columns=rename_map)

def is_derived_column(col):
    """True for products and magnitudes of several axes, e.g. "AccelX*AccelY" or "AccelXY"."""
    return re.search(r"[*^]|_mul|[xyz]{2,}$", col.lower()) is not None

def add_calc_features(df):
    """Append pairwise-product and magnitude features for accel and gyro axes.
 
    Features added (if all three axes of each sensor are available):
        Accel: AccelX*AccelY, AccelXY, AccelY*AccelZ, AccelYZ,
               AccelZ*AccelX, AccelXZ, AccelXYZ_mul, AccelXYZ
        Gyro:  GyroX*GyroY,  GyroXY,  GyroY*GyroZ,  GyroYZ,
               GyroZ*GyroX,  GyroXZ,  GyroXYZ_mul,  GyroXYZ
 
    Args:
        df (pd.DataFrame): DataFrame with canonical column names (after calling
            :func:`feature_name_flexibility`).
 
    Returns:
        pd.DataFrame: The same DataFrame with additional columns appended.
    """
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
    """Split a pressure sequence into chunks at pen-lift (pressure=0) events (v1 strategy).
 
    Args:
        pressure (np.ndarray): 1-D array of raw pressure values.
        min_len (int | None): Minimum chunk length; shorter chunks are discarded.
        max_zero_seq_len (int): Maximum number of trailing zeros to retain.
        pressure_threshold (float): Rows ≤ this value are treated as "pen up".
 
    Returns:
        list[tuple[int, int]]: List of (start, end) row-index pairs (end exclusive).
    """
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
        
        # Discard too-short sequences
        if min_len is None or (end - start) >= min_len:
            chunks.append((start, end))
    return chunks

def find_chunks_v2(pressure, min_len=None, pressure_threshold=15.0):
    """Split a pressure sequence into chunks, skipping all zero-pressure rows (v2).
    Unlike v1, only the pen-down (pressure > 0) segments are returned.  This gives purely
    "active writing" windows with no silence padding.
 
    Args:
        pressure (np.ndarray): 1-D array of raw pressure values.
        min_len (int | None): Minimum chunk length; shorter chunks are discarded.
        pressure_threshold (float): Rows ≤ this value are treated as "pen up"
            (currently unused in v2 — zeros are detected as pressure == 0).
 
    Returns:
        list[tuple[int, int]]: (start, end) pairs for each active segment.
    """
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
    """Compute split points that divide a file into 'num_chunks' parts (v3).
    
    'num_chunks' represents the number of expected characters per writing task.
    This mimics the natural pause between written characters, giving one chunk per character.
 
    The trailing silence of the last chunk is capped at ``MAX_ZERO_SEQ_LEN``.
 
    Args:
        pressure (np.ndarray): 1-D pressure array.
        num_chunks (int): Desired number of output chunks (= number of characters).
        pressure_threshold (float): Values ≤ this are treated as silence.
 
    Returns:
        list[int]: Sorted boundary indices (length = num_chunks + 1).
            Consecutive pairs ``[i], [i+1]`` define each chunk's row range.
    """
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
    """Return the expected number of characters (chunks) for a given task / file.
 
    Tasks 1, 2, 4, 5 have fixed character counts.  For tasks 6–9 the count
    depends on which participant group wrote the file: participants 1–12 wrote
    17-character strings, later participants wrote 10-character strings.
 
    Args:
        task (int): Task identifier.
        file_basename (str): Filename (e.g. "PD07_task6.csv") used to infer
            participant number for tasks 6–9.
 
    Returns:
        int: Number of chunks to produce for this file.
    """
    # for v3, return chunk count (# of chars)
    if task not in (6,7,8,9):
        return {1:10, 2:10, 4:4, 5:5}.get(task, 1)

    participant = parse_participant(file_basename)

    if participant is None:
        return 10  # default
    file_num = participant[1]

    if 1 <= file_num <= 12:
        return 17
    else:
        return 10

def moving_average(x, w):
    """Compute a simple moving average of window size w.
 
    Args:
        x (array-like): 1-D input sequence.
        w (int): Window size.
 
    Returns:
        np.ndarray: Smoothed array of the same length as *x*.
    """
    out = np.empty(len(x), dtype=float) # create arr, same length as input pressure data
    cumsum = 0.0 # running sum of averaging window
    for i, v in enumerate(x):
        cumsum += v
        if i >= w: 
            cumsum -= x[i - w]
        out[i] = cumsum / min(i + 1, w)
    return out

def split_mountain_for_dataloader(pressure):
    """Partition a single stroke "mountain" into rising, middle, and falling phases.
 
    Strategy:
      - **Rising** phase: rows up to the first point where the MA-5 decreases
        (the smoothed signal stops climbing).
      - **Falling** phase: rows from the last point where raw pressure *increases*
        (the raw signal starts its final descent) to the end.
      - **Middle** phase: everything between rising and falling.

    Args:
        pressure (np.ndarray): 1-D pressure values for *one* mountain segment
            (already sliced from the full file).
 
    Returns:
        tuple[tuple, tuple, tuple] | None:
            ``((rise_start, rise_end), (mid_start, mid_end), (fall_start, fall_end))``
            as local indices into *pressure*, or ``None`` if the split is invalid
            (overlap between phases, or sequence too short).
    """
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
        if pressure[t] > pressure[t - 1]:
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
    """Find all "mountain" segments within a full pressure sequence.
    A mountain is a contiguous region where pressure > 0.
 
    Args:
        pressure (np.ndarray): Full 1-D pressure array for a file.
        min_len (int): Mountains shorter than this are discarded.
 
    Returns:
        list[tuple[int, int]]: (start, end) global row indices for each mountain.
    """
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


def load_test_list(path):
    """Read the recordings of a fixed test set.

    Args:
        path (str): CSV file with the columns ``participant`` (e.g. "PD999") and ``task``
            (e.g. 2), one row per test recording. The row order is the evaluation order.
            It holds participant IDs: keep it outside ``data/`` and do not commit it.

    Returns:
        list[tuple[tuple[str, int], int]]: e.g. ``[(("PD", 999), 2), ...]``.
    """
    df = pd.read_csv(path)
    keys = [(parse_participant(p), int(t)) for p, t in zip(df["participant"], df["task"])]
    if any(participant is None for participant, _ in keys):
        raise ValueError(f"{path}: participants must look like PD7 or CTL12")
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: the same recording is listed more than once")
    return keys

def split_by_test_list(file_samples, test_list):
    """Put the listed recordings into the test set, in list order, and the rest into training."""
    by_key = {}
    for sample in file_samples:
        key = (parse_participant(sample[0]), sample[2])
        if key in by_key:
            raise ValueError("Two files belong to the same participant and task; the test list is ambiguous")
        by_key[key] = sample
    missing = [key for key in test_list if key not in by_key]
    if missing:
        raise ValueError(f"{len(missing)} of {len(test_list)} recordings in the test list were not found in the data")
    test_keys = set(test_list)
    train_files = [sample for key, sample in by_key.items() if key not in test_keys]
    return train_files, [by_key[key] for key in test_list]


def split_dataset_all_zero_chunks(root_dir, feature_cols, normalize=True, test_ratio=0.2, tasks=None,
                                  version=1, min_len=None, max_len=None, seq_len=200, segment_type="rising",
                                  data_dir=None, pressure_threshold=15.0, augmentation=False, test_list=None):
    """Walk root_dir and build train/test :class:`ZebraWritingDataset` objects.
 
    This discovers all CSV files, slices them into chunks according to the chosen
    sequencing version, fits a :class:`StandardScaler` on the training split, and returns two
    :class:`ZebraWritingDataset` instances.
 
    Args:
        root_dir (str): Root directory to search for ``*.csv`` files recursively.
        feature_cols (list[str]): Column names to use as model input features.
        normalize (bool): Whether to standardise features with a fitted scaler.
        test_ratio (float): Fraction of files (by count) held out for testing.
        tasks (list[int] | None): If set, only files matching these task numbers
            are included; ``None`` includes all tasks.
        version (int): Chunking strategy (1–5); see module docstring.
        min_len (int | None): Minimum chunk length; shorter chunks are dropped.
        max_len (int | None): Maximum chunk length; very long chunks are split
            (v1/v2/v3 only; ignored for v4/v5).
        seq_len (int): Window size for the sliding-window strategy (v4 only).
        segment_type (str): Which mountain phase to keep — ``"rising"``,
            ``"middle"``, or ``"falling"`` (v5 only).
        data_dir (str | None): Passed through to :class:`ZebraWritingDataset`
            (informational; not used for file lookup — *root_dir* is used instead).
        pressure_threshold (float): Values <= this are treated as pen-up / silence.
        augmentation (bool): Enable augmentation for the training set.
        test_list (list | None): Fixed test recordings from :func:`load_test_list`.
            If given, *test_ratio* is ignored and all other files are used for training.
 
    Returns:
        tuple[:class:`ZebraWritingDataset`, :class:`ZebraWritingDataset`]:
            ``(train_dataset, test_dataset)``.
    """
    assert version in (1, 2, 3, 4, 5), "version must be 1,2,3,4,5"
    if tasks is not None:
        tasks = set(int(t) for t in tasks)

    label_map = {"CTL": 0, "PD": 1}
    all_file_samples = []

    # Discover all CSV files and extract metadata from filename
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if not file.lower().endswith(".csv"):
                continue

            f = os.path.join(root, file)

            # determine class from fname
            participant = parse_participant(file)
            if participant is None:
                continue # skip if no PD, CTL head
            label_id = label_map[participant[0]]

            # detect task
            task = parse_task(file)
            if task is None:
                continue
            if tasks is not None and task not in tasks:
                continue

            all_file_samples.append((f, label_id, task))

    # split train test, file level
    # os.walk returns files in an order that depends on the machine, so sort them first:
    # the same seed then gives the same split everywhere
    all_file_samples.sort()
    if test_list is not None:
        train_files, test_files = split_by_test_list(all_file_samples, test_list)
    else:
        np.random.shuffle(all_file_samples)
        split_idx = int(len(all_file_samples) * (1 - test_ratio))
        train_files = all_file_samples[:split_idx]
        test_files = all_file_samples[split_idx:]

    def generate_chunk_samples(file_list):
        """Convert a list of (file, label, task) tuples into sequence samples.
 
        For each file, the chosen chunking strategy is applied to produce a list
        of ``(path, label, start_idx, end_idx)`` entries.
 
        Args:
            file_list (list[tuple]): Output of the file-discovery step above.
 
        Returns:
            list[tuple]: sequence samples suitable for :class:`ZebraWritingDataset`.
        """
        samples = []
        for f, label_id, task in file_list:
            df = pd.read_csv(f)
            df = feature_name_flexibility(df)

            pressure = df["Pressure"].values

            # Apply seqence extraction based on sequencing version 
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

    # Fit scaler on training data only to prevent data leakage
    scaler = None
    if normalize and len(train_samples) > 0:
        all_train_data = []
        for path, _, start, end in train_samples:
            df = pd.read_csv(path)
            df = feature_name_flexibility(df)
            df = add_calc_features(df)
            x = df[feature_cols].values[start:end].copy()  # a view would keep the whole file in memory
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
    """Pad a batch of variable-length sequences by replicating the final value.
    Instead of zero-padding (which introduces an artificial "silence" signal),
    this strategy extends each sequence by repeating its last timestep.
 
    Args:
        sequences (list[torch.Tensor]): Each tensor has shape ``(T_i, F)`` where
            T_i may differ across the batch.
 
    Returns:
        tuple:
            - **sequences_padded** (torch.Tensor): Shape ``(B, T_max, F)``.
            - **pads** (torch.Tensor): Boolean mask of shape ``(B, T_max)``
              where 1 indicates a padded (non-real) timestep.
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
    """Collate a list of dataset items into a padded batch tensor so that variable-length
    sequences can be stacked into a single tensor.
 
    Args:
        batch (list[tuple]): Each element is ``(x, label, filename)`` from
            :meth:`ZebraWritingDataset.__getitem__`.
        pad_type (str): Padding strategy — ``"zero"`` (pad with 0.0) or
            ``"replicate"`` (repeat the last real timestep).
 
    Returns:
        tuple:
            - **sequences_padded** (torch.Tensor): ``(B, T_max, F)``
            - **labels** (torch.Tensor): ``(B,)`` int64
            - **file_names** (tuple[str]): Source filenames for traceability.
            - **pads** (torch.Tensor | None): Pad mask ``(B, T_max)`` — only
              returned for ``pad_type="replicate"``; ``None`` for zero padding.
    """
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
                    version=1, min_len=None, max_len=None, seq_len=200, segment_type="rising", pressure_threshold=15.0, augmentation=False,
                    test_list=None):
    train_dataset, test_dataset = split_dataset_all_zero_chunks(
        root_dir, feature_cols, normalize, test_ratio=test_ratio, tasks=tasks,
        version=version, min_len=min_len, max_len=max_len, seq_len=seq_len, segment_type=segment_type,
        data_dir=root_dir, pressure_threshold=pressure_threshold, augmentation=augmentation, test_list=test_list
    )
    """Build datasets and wrap in DataLoaders.
 
    Args:
        root_dir (str): Root directory containing the CSV files.
        feature_cols (list[str]): Feature column names.
        batch_size (int): Number of samples per mini-batch.
        normalize (bool): Whether to z-score normalise features.
        test_ratio (float): Fraction of files held out for the test set.
        tasks (list[int]): Task filter (empty list or ``[]`` = all tasks).
        version (int): Chunking strategy (1–5).
        min_len (int | None): Minimum chunk length.
        max_len (int | None): Maximum chunk length (triggers sub-division).
        seq_len (int): Sliding-window length for v4.
        segment_type (str): Mountain phase for v5 (``"rising"``/``"middle"``/``"falling"``).
        pressure_threshold (float): Silence threshold.
        augmentation (bool): Enable augmentation on the training loader.
        test_list (list | None): Fixed test recordings from :func:`load_test_list`.
 
    Returns:
        tuple[:class:`DataLoader` | None, :class:`DataLoader`]:
            ``(train_loader, test_loader)``.  *train_loader* is ``None`` when
            the training split is empty (e.g. ``test_ratio=1.0``).
    """
    # Only build train_loader if there are training samples (for eval purposes)
    if len(train_dataset) > 0:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    else:
        train_loader = None
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    return train_loader, test_loader


class BucketBatchSampler(Sampler):
    """A batch sampler that groups sequences of similar length into the same batch.
 
    Args:
        dataset (:class:`ZebraWritingDataset`): Dataset whose samples have
            ``(path, label, start, end)`` entries.
        batch_size (int): Number of samples per batch.
        shuffle (bool): If True, add length noise and shuffle batch order (for
            training).  If False, sort deterministically by true length (for eval).
        noise (float): Std-dev of the noise relative to sequence length
            (e.g. 0.5 = 50 % of the true length).
        seed (int): Random seed for reproducibility.
    """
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