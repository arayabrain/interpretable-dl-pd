# Usage: python task_rank.py
import os
import re
import torch
import yaml
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from models import LSTMClassifier
from models import LSTMAttentionClassifier
from models import BiLSTMAttentionClassifier
from models import TransformerClassifier
from models import LSTMCNNClassifier
from models import ConvBlockClassifier
from dataloader import get_dataloaders, ZebraWritingDataset
from dataloader import collate_fn

# set to model and corresponding config
model_path = '/path/to/model.pth'
config_path = '/path/to/model/config.yaml'

# Set LOAD_FROM_SAVED_DATASET to True to load test dataset from previous run
LOAD_FROM_SAVED_DATASET = True
test_dataset_path_import = "test_dataset_araya.pt"
test_dataset_path_export = "test_dataset_export.pt"

# name of output file
results_csv = 'task_accuracies.csv'

with open(config_path, "r") as file:
    config = yaml.safe_load(file)

feature_cols = config["features"]
SEQ_LEN = config["seq_len"]
BATCH_SIZE = config["batch_size"]
HIDDEN_DIM = config["hid_dim"]
NUM_CLASSES = config["num_classes"]
TEST_RATIO = config["test_ratio"]
MODEL = config["model"]
MODEL_CLASSES = {
        "LSTMClassifier": LSTMClassifier,
        "LSTMAttentionClassifier": LSTMAttentionClassifier,
        "BiLSTMAttentionClassifier": BiLSTMAttentionClassifier,
        "TransformerClassifier": TransformerClassifier,
        "LSTMCNNClassifier": LSTMCNNClassifier,
        "ConvBlockClassifier": ConvBlockClassifier,
    }

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
np.random.seed(config["seed"])

# Instantiate the model
if MODEL in MODEL_CLASSES:
    if MODEL == "ConvBlockClassifier":
        num_blocks = config["num_blocks"]
        model = MODEL_CLASSES[MODEL](
            input_dim=len(feature_cols),
            hidden_dim=HIDDEN_DIM,
            num_blocks=num_blocks,
            num_classes=NUM_CLASSES,
            p_drop=config["dropout"] #incl dropout
        )
    else:
        model = MODEL_CLASSES[MODEL](
            input_dim=len(feature_cols),
            hidden_dim=HIDDEN_DIM,
            num_classes=NUM_CLASSES
        )
else:
    raise ValueError(f"Unknown MODEL: {MODEL}")
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

if LOAD_FROM_SAVED_DATASET and os.path.exists(test_dataset_path_import):
    print(f"Loading test dataset from {test_dataset_path_import} ...")
    test_dataset = torch.load(test_dataset_path_import)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
else:
    # full dataloader
    train_loader, test_loader = get_dataloaders(
        root_dir="./data",
        feature_cols=feature_cols,
        seq_len=SEQ_LEN,
        batch_size=BATCH_SIZE,
        test_ratio=TEST_RATIO,
        tasks=config["tasks"]
    )

    # export test dataset for future reproducibility
    torch.save(test_loader.dataset, test_dataset_path_export)
    print(f"Saved test dataset to {test_dataset_path_export}")

# Attach task_id to each sample in test_dataset
test_dataset = test_loader.dataset
task_ids = []
for sample in test_dataset.samples:
    path = sample[0]
    m = re.search(r"【task(\d+)】", os.path.basename(path))
    task_ids.append(int(m.group(1)) if m else -1)

# filter dataset by task
def get_task_subset(dataset, task_ids, task_id):
    indices = [i for i, t in enumerate(task_ids) if t == task_id]
    if not indices:
        return None, []
    return DataLoader(
        Subset(dataset, indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn
    ), [dataset.samples[i][0] for i in indices]

tasks = list(range(1,16)) # list of tasks to be ranked
results = []
files_per_task = []

for task_id in tasks:
    print(f"Evaluating task {task_id}...")
    task_loader, task_files = get_task_subset(test_dataset, task_ids, task_id)
    if task_loader is None:
        print(f"No test data for task {task_id}")
        results.append({"task": task_id, "accuracy": np.nan})  # store as NaN instead of string
        continue

    correct = 0
    total = 0
    with torch.no_grad():
        for x_batch, y_batch, _ in task_loader:
            x_batch = x_batch.to(device).float()
            y_batch = y_batch.to(device).long()
            outputs = model(x_batch)
            _, preds = torch.max(outputs, dim=1)
            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)

    accuracy = correct / total if total > 0 else 0
    print(f"Task {task_id} accuracy: {accuracy:.4f}")
    results.append({"task": task_id, "accuracy": accuracy})
    files_per_task.extend([{"task": task_id, "file": f} for f in task_files])

# save csv
df_results = pd.DataFrame(results)
df_results.to_csv(results_csv, index=False)
print(f"Saved results to {results_csv}")

# save file list csv
files_csv = "task_files.csv"
df_files = pd.DataFrame(files_per_task)
df_files.to_csv(files_csv, index=False)
print(f"Saved evaluated file list to {files_csv}")

# save plot
df_plot = df_results.dropna()  #drop tasks with no test data?
df_plot = df_plot.sort_values("accuracy", ascending=False)

plt.figure(figsize=(10, 6))
bars = plt.bar(df_plot["task"].astype(str), df_plot["accuracy"])
plt.ylabel("Accuracy")
plt.xlabel("Task")
plt.title("Task Accuracies (Ranked High → Low)")
plt.xticks(rotation=45, ha="right")

#annotate bars
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.2f}", ha="center", va="bottom")

plt.tight_layout()
plt.savefig("task_accuracies_plot.png", dpi=300)
plt.close()
print("Saved plot to task_accuracies_plot.png")