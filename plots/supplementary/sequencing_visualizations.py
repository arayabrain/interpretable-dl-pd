# Usage: python sequencing_visualizer.py
# (note: set own DATA_FOLDERS path before running)
# Description: Saves plots visualizing the different sequencing methods

import os
import glob
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

OUT_DIR = "./sequencing_plots" # plots saved here

# Folder containing CSV files
DATA_ROOT = "../../data"

CONFIG = {

    # Format for plt saving - for lighter performance, set to jpg.
    "save_format": "tiff", # tiff, jpg, png

    # which versions to run
    # v1: stroke-level segmentation
    # v2: stroke-level segmentation (cut pen lift time)
    # v3: word-level segmentation
    # v4: fixed length segmentation
    # v5: phase (rising/horizontal/falling) segmentation
    "versions_to_run": [1, 2, 3, 4, 5],

    # limit files saved per task folder (None = all)
    "max_files_per_task": 10,

    # tasks per version
    "tasks_per_version": {
        1: [1,2,4,5,6,7,8,9],
        2: [1,2,4,5,6,7,8,9],
        3: [1,2,4,5,6,7,8,9],
        4: [1,2,4,5,6,7,8,9],
        5: [1,2,4,5,6,7,8,9],
    },

    # parameters
    "min_len": 10,
    "max_len": None,
    "seq_len": 200,

    # v5 options (unused now but kept for minimal diff)
    "sub_chunk_parts": ["rising", "middle", "falling"],
}

MAX_ZERO_SEQ_LEN = 200
MIN_MOUNTAIN_LEN = 10
SMOOTH_WINDOW = 11
SMOOTH_POLY = 2


def plot_chunks(pressure, chunks, save_path, title, version=None):

    plt.figure(figsize=(12, 4))

    colors = plt.cm.tab20.colors

    MAX_LEGEND_ENTRIES = 24

    for i, (s, e) in enumerate(chunks):

        if i < MAX_LEGEND_ENTRIES:
            label = f"Chunk {i+1}"

        elif i == MAX_LEGEND_ENTRIES:
            remaining = len(chunks) - MAX_LEGEND_ENTRIES
            label = f"... +{remaining} more"

        else:
            label = None

        if version == 4:
            color = colors[0]  # same blue for all fixed-length chunks
        else:
            color = colors[i % len(colors)]

        plt.plot(
            range(s, e),
            pressure[s:e],
            color=color,
            label=label
        )

        plt.axvline(
            s,
            color="gray",
            linestyle="--",
            alpha=0.5
        )

        plt.axvline(
            e,
            color="gray",
            linestyle="--",
            alpha=0.5
        )

    plt.title(title)
    plt.xlabel("Timestep")
    plt.ylabel("Pressure")

    if version != 4:
        plt.legend(
            loc="upper right",
            fontsize=7,
            ncol=2
        )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

def find_chunks_v1(pressure, min_len=None, max_zero_seq_len=200):

    chunks = []
    i, n = 0, len(pressure)

    while i < n and pressure[i] == 0:
        i += 1

    while i < n:

        start = i

        while i < n and pressure[i] != 0:
            i += 1

        while i < n and pressure[i] == 0:
            i += 1

        end = i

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

def find_chunks_v2(pressure, min_len=None):

    chunks = []
    i, n = 0, len(pressure)

    while i < n and pressure[i] == 0:
        i += 1

    while i < n:

        start = max(0, i - 1)

        while i < n and pressure[i] != 0:
            i += 1

        end = min(n, i + 1)

        if min_len is None or (end - start) >= min_len:
            chunks.append((start, end))

        while i < n and pressure[i] == 0:
            i += 1

    return chunks

def get_chunks_indices(pressure, num_chunks):

    zero_mask = (pressure == 0)

    zero_diff = np.diff(
        np.concatenate(([0], zero_mask.astype(int), [0]))
    )

    starts = np.where(zero_diff == 1)[0]
    ends = np.where(zero_diff == -1)[0]

    valid = ends < len(pressure)
    starts = starts[valid]
    ends = ends[valid]

    zero_lengths = ends - starts

    num_splits = num_chunks - 1

    longest_idx = np.argsort(zero_lengths)[::-1][:num_splits]

    split_points = sorted(ends[longest_idx])

    split_points = [0] + split_points + [len(pressure)]

    return split_points


def compute_task_chunks(task, basename):

    if task not in (6,7,8,9):
        return {1:10, 2:10, 4:4, 5:5}.get(task, 1)

    m = re.match(r"(PD|CTL)(\d+)", basename)

    if not m:
        return 10

    file_num = int(m.group(2))

    if 1 <= file_num <= 12:
        return 17
    else:
        return 10

def extract_mountains_indices(pressure):

    mountains = []

    in_mountain = False
    start_idx = 0

    for i, p in enumerate(pressure):

        if not in_mountain and p > 0:
            in_mountain = True
            start_idx = i

        elif in_mountain and p == 0:

            end_idx = i

            if end_idx - start_idx >= MIN_MOUNTAIN_LEN:
                mountains.append((start_idx, end_idx))

            in_mountain = False

    if in_mountain:

        end_idx = len(pressure)

        if end_idx - start_idx >= MIN_MOUNTAIN_LEN:
            mountains.append((start_idx, end_idx))

    return mountains


def split_mountain(pressure):

    n = len(pressure)

    window = min(SMOOTH_WINDOW, n)

    if window % 2 == 0:
        window -= 1

    window = max(3, window)

    smoothed = savgol_filter(
        pressure,
        window,
        SMOOTH_POLY
    )

    diff = np.diff(smoothed)

    rising_end = np.argmax(diff <= 0)

    falling_start = n - np.argmax(diff[::-1] >= 0)

    return (
        (0, rising_end),
        (rising_end, falling_start),
        (falling_start, n)
    )

def plot_rmf_sequence(pressure, mountains_splits, save_path, title):

    plt.figure(figsize=(12,4))

    x = np.arange(len(pressure))

    plt.plot(x, pressure, color="lightgray", label="Zero / No mountain")

    first_rising = True
    first_middle = True
    first_falling = True

    for (start, end), (rising, middle, falling) in mountains_splits.items():

        # Rising
        r_start = start - 1 if start > 0 else start
        r_end = start + rising[1]

        if r_end > r_start:
            plt.plot(
                x[r_start:r_end+1],
                pressure[r_start:r_end+1],
                color="blue",
                linewidth=2,
                label="Rising" if first_rising else ""
            )
            first_rising = False

        # Middle
        m_start = start + middle[0]
        m_end = start + middle[1]

        if m_end >= m_start:
            plt.plot(
                x[m_start:m_end+1],
                pressure[m_start:m_end+1],
                color="orange",
                linewidth=2,
                label="Middle" if first_middle else ""
            )
            first_middle = False

        # Falling
        f_start = start + falling[0]
        f_end = min(len(pressure), end + 1)

        if f_end > f_start:
            plt.plot(
                x[f_start:f_end],
                pressure[f_start:f_end],
                color="red",
                linewidth=2,
                label="Falling" if first_falling else ""
            )
            first_falling = False

    plt.title(title)
    plt.xlabel("Index")
    plt.ylabel("Pressure")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def visualize():

    files = []

    # Recursively find all CSV files under DATA_ROOT
    files = []

    for root, _, filenames in os.walk(DATA_ROOT):
        for filename in filenames:
            if filename.lower().endswith(".csv"):
                files.append(os.path.join(root, filename))

    print("Found",len(files),"files")

    versions_to_run = CONFIG["versions_to_run"]

    output_counts = {}

    for version in versions_to_run:

        for f in files:

            basename = os.path.basename(f)

            m = re.search(r"task(\d+)",basename.lower())

            if not m:
                continue

            task = int(m.group(1))

            if task not in CONFIG["tasks_per_version"][version]:
                continue

            key = (version, task)
            count = output_counts.get(key, 0)
            max_limit = CONFIG["max_files_per_task"]

            if max_limit is not None and count >= max_limit:
                continue

            df = pd.read_csv(f)
            pressure = df["Pressure"].values


            if version == 1:

                chunks = find_chunks_v1(pressure, CONFIG["min_len"])


            elif version == 2:

                chunks = find_chunks_v2(pressure, CONFIG["min_len"])


            elif version == 3:

                num_chunks = compute_task_chunks(task, basename)

                split_points = get_chunks_indices(pressure, num_chunks)

                chunks = [
                    (split_points[i], split_points[i+1])
                    for i in range(len(split_points)-1)
                ]


            elif version == 4:

                seq_len = CONFIG["seq_len"]
                stride = seq_len // 2

                chunks = [
                    (i,i+seq_len)
                    for i in range(
                        0,
                        len(pressure)-seq_len+1,
                        stride
                    )
                ]

            elif version == 5:

                mountains = extract_mountains_indices(pressure)

                mountains_splits = {}

                for s,e in mountains:

                    rising,middle,falling = split_mountain(
                        pressure[s:e]
                    )

                    mountains_splits[(s,e)] = (
                        rising,
                        middle,
                        falling
                    )

                save_dir = os.path.join(
                    OUT_DIR,
                    f"v{version}",
                    f"task{task}"
                )

                os.makedirs(save_dir,exist_ok=True)

                save_path = os.path.join(
                    save_dir,
                    basename.replace(
                        ".csv",
                        f'.{CONFIG["save_format"]}'
                    )
                )

                plot_rmf_sequence(
                    pressure,
                    mountains_splits,
                    save_path,
                    f"{basename} v{version}"
                )

                output_counts[key] = count + 1
                continue


            save_dir = os.path.join(
                OUT_DIR,
                f"v{version}",
                f"task{task}"
            )

            os.makedirs(save_dir,exist_ok=True)

            save_path = os.path.join(
                save_dir,
                basename.replace(
                    ".csv",
                    f'.{CONFIG["save_format"]}'
                )
            )

            plot_chunks(
                pressure,
                chunks,
                save_path,
                f"{basename} v{version}",
                version=version
            )

            output_counts[key] = count + 1

    print("Done")


if __name__ == "__main__":
    visualize()