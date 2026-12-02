import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

# Silence TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from tensorboard.backend.event_processing import event_accumulator

# Path to tensorboard log folder (should contain file beginning with "events.out.tfevents")
LOG_DIRS = [
    "./logs/Model_Comparison/CNN",
    "./logs/Model_Comparison/LSTM",
    "./logs/Model_Comparison/BiLSTM_Attention",
    "./logs/Model_Comparison/Transformer"
]
# Names of curves on graph (SAME ORDER AS LOG_DIRS)
LOG_NAMES = [
    "CNN",
    "LSTM",
    "BiLSTM + Attention",
    "Transformer",
]

# Title of plot
PLT_TITLE = "Model Comparison"

TAG = "Accuracy/test"
OUT_DIR = "plots"
STEP_CAP = 200

if len(LOG_DIRS) != len(LOG_NAMES):
    raise ValueError("LOG_DIRS and LOG_NAMES must have the same length")

os.makedirs(OUT_DIR, exist_ok=True)
plt.figure(figsize=(9, 5))

model_accuracies = {}


# Load tensorboard data
for log_dir, run_label in zip(LOG_DIRS, LOG_NAMES):

    if not os.path.isdir(log_dir):
        print(f"Directory not found: {log_dir}")
        continue

    event_files = sorted(
        glob.glob(os.path.join(log_dir, "events.out.tfevents.*"))
    )

    if not event_files:
        print(f"No tfevents files in {log_dir}")
        continue

    all_steps = []
    all_values = []

    for event_file in event_files:
        print(f"Loading {event_file}")

        ea = event_accumulator.EventAccumulator(
            event_file,
            size_guidance={event_accumulator.SCALARS: 0},
        )
        ea.Reload()

        if TAG not in ea.Tags()["scalars"]:
            print(f"{TAG} not found in this file")
            continue

        for e in ea.Scalars(TAG):
            if e.step <= STEP_CAP:
                all_steps.append(e.step)
                all_values.append(e.value)

    if not all_values:
        print(f"No Accuracy/test data for {run_label}")
        continue

    plt.plot(all_steps, all_values, label=run_label)

    print(f"Max Accuracy ({run_label}): {max(all_values):.6f}")

    model_accuracies[run_label] = all_values


if model_accuracies:
    master_df = pd.DataFrame(dict(
        [(k, pd.Series(v)) for k, v in model_accuracies.items()]
    ))

    master_csv_path = os.path.join(OUT_DIR, PLT_TITLE.replace(" ", "_")+"_Accuracy.csv")
    master_df.to_csv(master_csv_path, index=False)
    print(f"\nSaved accuracies CSV to {master_csv_path}")
else:
    print("No data collected. Exiting.")
    exit()


summary_path = os.path.join(OUT_DIR, PLT_TITLE.replace(" ", "_")+"_summary_max.txt")

lines = []
lines.append("Maximum Accuracy Per Model\n")
lines.append("=" * 40 + "\n\n")

for col in master_df.columns:
    max_val = master_df[col].max()
    lines.append(f"{col}\n")
    lines.append("-" * len(col) + "\n")
    lines.append(f"  Max Accuracy: {max_val:.6f}\n\n")

with open(summary_path, "w") as f:
    f.writelines(lines)

print(f"Saved summary to {summary_path}")

plt.xlabel("Step")
plt.ylabel("Test Accuracy")
plt.title(PLT_TITLE)
plt.legend()
plt.grid(True)
plt.ylim(0.5, 1.0)
plt.tight_layout()

fig_path = os.path.join(OUT_DIR, PLT_TITLE.replace(" ", "_")+"_plot.png")
plt.savefig(fig_path, dpi=150)
plt.show()

print(f"Saved plot to {fig_path}")
