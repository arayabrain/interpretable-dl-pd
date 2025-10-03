# usage: python save_plots_char_chunks.py
# saves folder of plots

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

INPUT_FOLDER = "../data/PD"
TASK = 2
NUM_CHUNKS = 10 #chunks considered as letters, for example the e, x, a, m...

output_folder = f"plots_task{TASK}_longest_zeros"
os.makedirs(output_folder, exist_ok=True)

# split pressure into chunks - find 9 longest pressure=0 seq, and split at those points.
# TODO 
def get_chunks(pressure, num_chunks=NUM_CHUNKS):
    zero_mask = (pressure == 0)
    zero_diff = np.diff(np.concatenate(([0], zero_mask.astype(int), [0])))
    starts = np.where(zero_diff == 1)[0]
    ends = np.where(zero_diff == -1)[0]

    # ignore long zero at the very end 
    valid = ends < len(pressure)
    starts = starts[valid]
    ends = ends[valid]

    zero_lengths = ends - starts
    # longest zeros to make chunks
    num_splits = num_chunks - 1
    if len(zero_lengths) < num_splits:
        longest_idx = np.argsort(zero_lengths)[::-1]
    else:
        longest_idx = np.argsort(zero_lengths)[::-1][:num_splits]

    split_points = sorted(ends[longest_idx])
    split_points = [0] + split_points + [len(pressure)]
    chunks = [pressure[split_points[i]:split_points[i+1]] for i in range(len(split_points)-1)]
    return chunks, split_points

def plot_chunks(pressure, split_points, filename, save_path):
    plt.figure(figsize=(12, 4))
    num_chunks = len(split_points) - 1
    colors = plt.cm.get_cmap('tab20', num_chunks)

    for i in range(num_chunks):
        start, end = split_points[i], split_points[i+1]
        plt.plot(range(start, end), pressure[start:end], color=colors(i), label=f"Chunk {i+1}")
        plt.axvline(end, color='black', linestyle='--', alpha=0.3)

    plt.title(f"Pressure Chunks: {filename}")
    plt.xlabel("Time")
    plt.ylabel("Pressure")
    plt.legend(loc='upper right', fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


for filename in os.listdir(INPUT_FOLDER):
    if not filename.lower().endswith(".csv"):
        continue
    # prevent loading task10 11 ets as task1
    if not re.search(rf"task{TASK}(\D|$)", filename.lower()):
        continue

    file_path = os.path.join(INPUT_FOLDER, filename)
    df = pd.read_csv(file_path)
    if 'Pressure' not in df.columns:
        print(f"Skipping {filename}: no 'Pressure' column")
        continue

    pressure = df['Pressure'].values
    chunks, split_points = get_chunks(pressure, num_chunks=NUM_CHUNKS)

    save_path = os.path.join(output_folder, f"{os.path.splitext(filename)[0]}.jpg")
    plot_chunks(pressure, split_points, filename, save_path)
    print(f"Saved {filename} - {save_path}")

print("All saved")