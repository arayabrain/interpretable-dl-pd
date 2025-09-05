import os
import re
import torch
import yaml
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from models import ConvBlockClassifier
from dataloader import get_dataloaders, ZebraWritingDataset

model_path = '/home/ahadjiev/zebra-analysis/saved_models/ConvBlockClassifier_MLP_dropout4_droptask1114_epoch250.pth'
config_path = "/home/ahadjiev/zebra-analysis/outputs/2025-08-21/18-18-31_ConvBlockClassifier_MLP_dropout4_droptask1114puts/2025-08-21/18-18-31_ConvBlockClassifier_MLP_dropout4_droptask1114/2025-08-21/18-18-31_ConvBlockClassifier_MLP_dropout4_droptask1114/.hydra/config.yaml"
results_csv = "task_accuracies.csv"

with open(config_path, "r") as file:
    config = yaml.safe_load(file)

feature_cols = config["features"]
SEQ_LEN = config["seq_len"]
BATCH_SIZE = config["batch_size"]
HIDDEN_DIM = config["hid_dim"]
NUM_CLASSES = config["num_classes"]
TEST_RATIO = config["test_ratio"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ConvBlockClassifier(input_dim=len(feature_cols), hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

#full dataloader
train_loader, test_loader = get_dataloaders(
    root_dir="./data",
    feature_cols=feature_cols,
    seq_len=SEQ_LEN,
    batch_size=BATCH_SIZE,
    test_ratio=TEST_RATIO,
    tasks=list(range(1,16))  #all tasks
)

# Attach task_id to each sample in test_dataset
test_dataset = test_loader.dataset
task_ids = []
for sample in test_dataset.samples:
    path = sample[0]
    m = re.search(r"【task(\d+)】", os.path.basename(path))
    task_ids.append(int(m.group(1)) if m else -1)

#filter dataset by task
def get_task_subset(dataset, task_ids, task_id):
    indices = [i for i, t in enumerate(task_ids) if t == task_id]
    if not indices:
        return None, []
    return DataLoader(Subset(dataset, indices), batch_size=BATCH_SIZE, shuffle=False),[dataset.samples[i][0] for i in indices]

tasks = list(range(1,16))
results = []
files_per_task = []

for task_id in tasks:
    print(f"Evaluating task {task_id}...")
    task_loader, task_files = get_task_subset(test_dataset, task_ids, task_id)
    if task_loader is None:
        print(f"No test data for task {task_id}")
        results.append({"task": task_id, "accuracy": "no test data"})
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