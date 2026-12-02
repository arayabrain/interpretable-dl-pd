import os, sys
import torch
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import yaml
from captum.attr import IntegratedGradients, NoiseTunnel, Occlusion
from tqdm import tqdm
from termcolor import cprint
from os.path import join

# This script lives in plots/main. Add the repository root to the import path so that
# dataloader.py and models/ can be imported, and use it to locate the data and the model.
REPO_ROOT = os.path.abspath(join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from dataloader import get_dataloaders
from models import (
    LSTMClassifier,
    LSTMAttentionClassifier,
    BiLSTMAttentionClassifier,
    TransformerClassifier,
    LSTMCNNClassifier,
    ConvBlockClassifier
)
from dataloader import split_mountain_for_dataloader

import warnings
warnings.filterwarnings("ignore")
# plt.rcParams["font.family"] = "Source Han Code JP"

# ------ Parameters -------
ATTRIBUTION = "Occlusion" # IG / Occlusion
ZERO_CLIP_OCC = False

USE_ALL_SAMPLES = True # False
N_SAMPLES = 100 # only used if USE_ALL_SAMPLES is False
PLOT_EVERY_N = 100 # plot every N-th sample; use 1 or "all" to plot all

TEMPORAL_AGG = "mean" # mean / sum / max - how to aggregate IG over time per-sample
LIK_THRESH = 0.0 # only use correct samples with likelihood above this for overall avg. Default: 0.0
REMOVE_ZERO_PADDING = True # whether to remove zero-padding steps at the end of sequences before analysis

# path to model to analyze res from
MODEL = "ConvBlockClassifier_v1_256_epoch200" # "ConvBlockClassifier_v3_d4_hd256_epoch150"
model_path = join(REPO_ROOT, "saved_models", f"{MODEL}.pth")
config_path = join(REPO_ROOT, "outputs", MODEL, "config.yaml")


def attr_temporal_agg(attr: torch.Tensor): # attr: ( t, d=20 )
    if TEMPORAL_AGG == "max":
        agg_ig = attr.max(dim=0).values.numpy()
    elif TEMPORAL_AGG == "mean":
        agg_ig = attr.mean(dim=0).numpy()
    elif TEMPORAL_AGG == "sum":
        agg_ig = attr.sum(dim=0).numpy()
    else:
        raise ValueError("TEMPORAL_AGG must be mean or max")
    return agg_ig


def path2task(path) -> int:
    return int(path.split("【")[-1].split("】")[0].replace("task", ""))

def path2subject(path) -> str:
    return path.split("】")[1].split("_")[1] # e.g.) CTL1, PD1


def find_zero_pad(pressure):
    nonzero_area = ~np.isclose(pressure, 0.0, atol=1e-5)
    for i in range(len(nonzero_area)):
        if sum(nonzero_area[i:]) == 0:
            return np.array([False] * i + [True] * (len(pressure) - i))
    return np.array([False] * len(pressure))


class IGAccumulatorForSplitMountains:
    def __init__(self, scaler, features: list[str]):
        self.scaler = scaler
        self.features = features

        self.split_agg_ig = {"rising": [], "middle": [], "falling": []}
        self.split_agg_ig_subjects = {f"{k}_subjects": [] for k in self.split_agg_ig.keys()}

    def accumulate(self, ig, input_tensor, subject_id: str):
        """
        Args:
            ig ( t, d=20 ): _description_
            input_tensor ( t, d=20 ): _description_
            subject_id: e.g. CTL1, PD1
        """
        pressure = self.scaler.inverse_transform(input_tensor.cpu().numpy())[:, 0]
        pad = find_zero_pad(pressure)
        ig = ig[~pad]
        pressure = pressure[~pad]
        rising, middle, falling = split_mountain_for_dataloader(pressure)
        
        for key, (start, end) in zip(self.split_agg_ig.keys(), [rising, middle, falling]):
            if end - start > 0:
                self.split_agg_ig[key].append(attr_temporal_agg(ig[start:end]))
                self.split_agg_ig_subjects[f"{key}_subjects"].append(subject_id)

        return rising, middle, falling
    
    def save_plots(self):
        split_agg_ig = {k: np.stack(v) for k, v in self.split_agg_ig.items()} # ( n_samples, d=20 )
        split_agg_ig_subjects = {k: np.array(v) for k, v in self.split_agg_ig_subjects.items()}
        np.savez(join(paths["overall"], "attribution_phases.npz"), **split_agg_ig, **split_agg_ig_subjects)

        x = np.arange(len(self.features))  # the label locations
        width = 0.25  # the width of the bars
        multiplier = 0

        fig, ax = plt.subplots(figsize=(12, 5), tight_layout=True)
        
        df_mean = pd.DataFrame(index=split_agg_ig.keys(), columns=self.features)
        df_sem = pd.DataFrame(index=split_agg_ig.keys(), columns=self.features)

        for part, agg_ig in split_agg_ig.items():
            means = np.nanmean(agg_ig, axis=0)
            sems = stats.sem(agg_ig, axis=0, nan_policy='omit')
            
            offset = width * multiplier
            ax.bar(x + offset, means, width, yerr=sems, label=part)
            multiplier += 1
            
            df_mean.loc[part] = means
            df_sem.loc[part] = sems

        # Add some text for labels, title and custom x-axis tick labels, etc.
        ax.set_ylabel('Attribution')
        ax.set_title('Average IG per Feature Across Split Mountains')
        ax.set_xticks(x + width, short_feature_cols, rotation=45)
        ax.legend(loc='upper right', ncols=3)
        filename = f"overall_averaged_correct_mountains_{len(split_agg_ig['rising'])}"
        fig.savefig(join(paths["overall"], f"{filename}.tiff"), dpi=300)
        plt.close()
        
        with open(join(paths["overall"], f"{filename}_data.csv"), "w") as f:
            df_mean.to_csv(f)
            f.write("\n")
            df_sem.to_csv(f)


#org plots
path_res = f"attribution_plots/{ATTRIBUTION}"
paths = {
    "with_labels_correct": join(path_res, "per_sample_with_labels_correct"),
    "with_labels_incorrect": join(path_res, "per_sample_with_labels_incorrect"),
    "averaged_correct": join(path_res, "per_sample_averaged_correct"),
    "averaged_incorrect": join(path_res, "per_sample_averaged_incorrect"),
    "overall": join(path_res, f"overall_agg-{TEMPORAL_AGG}_lik-{LIK_THRESH}"),
}

for p in paths.values():
    os.makedirs(p, exist_ok=True)

with open(config_path, "r") as file:
    config = yaml.safe_load(file)

feature_cols = config["features"]
SEQ_LEN = config["seq_len"]
BATCH_SIZE = config["batch_size"]
HIDDEN_DIM = config["hid_dim"]
NUM_CLASSES = config["num_classes"]
TEST_RATIO = config["test_ratio"]
SAVE_PATH = config["save_path"]
# MODEL_NAME = config["model_name"]
# MODEL_TYPE = config.get("model_type", "lstmcnn") 

np.random.seed(config["seed"])
torch.manual_seed(config["seed"])

device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")

model = ConvBlockClassifier(input_dim=len(feature_cols), hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# ConvBlockClassifier.forward takes (x, pad). With pad=None the model pools over the whole
# sequence, which is how this script evaluates the model (zero-padded batches, single samples
# for the attribution methods).
def forward_fn(x):
    return model(x, None)

_, test_loader = get_dataloaders(
    root_dir=join(REPO_ROOT, "data"),
    feature_cols=feature_cols,
    batch_size=BATCH_SIZE,
    test_ratio=TEST_RATIO,
    tasks=config["tasks"],
    version=1, # config["version"], FIXME
    min_len=5,
    max_len=800,
)

class_map = {0: "CTL", 1: "PD"}

# prevent bug with long feat names
def truncate_name(name, maxlen=10):
    return name if len(name) <= maxlen else name[:maxlen] + "..."

short_feature_cols = [truncate_name(f) for f in feature_cols]

# attribution - how much did the feature contribute to the result?
def compute_attributions(model, input_tensor, target_class): # input_tensor: ( 1, t, d=20 )
    if ATTRIBUTION == "IG":
        integrated_gradients = IntegratedGradients(forward_fn)
        integrated_gradients_nt = NoiseTunnel(integrated_gradients)
        attributions = integrated_gradients_nt.attribute(
            input_tensor,
            nt_samples=10,
            nt_type="smoothgrad_sq",
            target=target_class,
            # n_steps=200,
        )
    elif ATTRIBUTION == "Occlusion":
        occlusion = Occlusion(forward_fn)
        attributions = occlusion.attribute(
            input_tensor,
            strides=(1, 1),
            target=target_class,
            sliding_window_shapes=(3, 1),
            baselines=0,
        )
        if ZERO_CLIP_OCC:
            attributions = attributions.clip(min=0)
    else:
        raise ValueError(f"Unknown attribution type: {ATTRIBUTION}")
    
    return attributions.squeeze(0).detach().cpu()  # shape seq, features


split_igs = IGAccumulatorForSplitMountains(test_loader.dataset.scaler, short_feature_cols)

sample_idx = 0
all_sample_agg_ig = [] # temporally aggregated (mean or max) per sample
all_task_ids, all_subject_ids = [], []
classwise_igs = {0: [], 1: []}

with torch.no_grad():
    # collate_fn also returns the pad mask as a 4th item (None for zero padding); it is not used here
    for x_batch, y_batch, file_batch, *_ in tqdm(test_loader): # x_batch ( b, t, d=20 )
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        outputs = forward_fn(x_batch).softmax(dim=1)
        preds = torch.argmax(outputs, dim=1)

        for i in range(x_batch.size(0)):
            if not USE_ALL_SAMPLES and sample_idx >= N_SAMPLES:
                break
            
            filename = file_batch[i]

            label = y_batch[i].item()
            pred = preds[i].item()
            input_tensor = x_batch[i].unsqueeze(0) # ( 1, t, d=20 )
            attr = compute_attributions(model, input_tensor, pred) # ( t, d=20 )
            
            # NOTE: Remove zero-pressure steps at the end.
            if REMOVE_ZERO_PADDING:
                valid_steps = torch.logical_not(input_tensor[0, :, 0] == 0) # ( t, )
                attr = attr[valid_steps.cpu()] # ( t_valid, d=20 )
                input_tensor = input_tensor[:, valid_steps, :] # ( 1, t_valid, d=20 )

            correct = (pred == label)
            status = "correct" if correct else "incorrect"
            confident = (outputs[i, pred].item() >= LIK_THRESH)
            
            # accumulate for averages (all samples, independent of plotting)
            if correct and confident:
                agg_ig = attr_temporal_agg(attr)
                
                all_sample_agg_ig.append(agg_ig)
                classwise_igs[label].append(agg_ig)
                
                ri, mi, fa = split_igs.accumulate(
                    attr, input_tensor.squeeze(0), path2subject(filename)
                )
                
                all_task_ids.append(path2task(filename))
                all_subject_ids.append(path2subject(filename))
            # decide if we should plot this sample (for runs with too many samples skip some!!)
            do_plot = False
            if PLOT_EVERY_N == "all" or PLOT_EVERY_N == 1:
                do_plot = True
            elif sample_idx % PLOT_EVERY_N == 0:
                do_plot = True

            if do_plot:
                # "interleaved" stacked subplots (divide features into 4 for visual ease)
                num_features = len(feature_cols)
                num_groups = 4
                features_per_group = int(np.ceil(num_features / num_groups))

                fig, axes = plt.subplots(num_groups * 2, 1, figsize=(16, 4 * num_groups), sharex=True)

                for g in range(num_groups):
                    start = g * features_per_group
                    end = min((g + 1) * features_per_group, num_features)
                    group_features = feature_cols[start:end]

                    # subplot indices interleaved input + IG
                    ax_input = axes[2 * g]
                    ax_ig = axes[2 * g + 1]

                    # input values
                    for f_idx, f_name in enumerate(group_features, start=start):
                        ax_input.plot(
                            range(input_tensor.shape[1]),
                            input_tensor[0, :, f_idx].cpu().numpy(),
                            label=f_name,
                            lw=2.0 if f_name == "Pressure" else 1.0,
                            zorder=2.0 if f_name == "Pressure" else 1.0,
                        )
                    ax_input.set_ylabel("Input Value", fontsize=10)
                    ax_input.set_title(f"Input Features {start}-{end-1} - Sample {sample_idx} ({filename})", fontsize=12)
                    ax_input.grid(alpha=0.6)
                    ax_input.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
                    
                    if g == 0 and correct and confident:
                        # slightly color areas
                        ax_input.axvspan(ri[0], ri[1], color="yellow", alpha=0.1)
                        ax_input.axvspan(mi[0], mi[1], color="cyan", alpha=0.1)
                        ax_input.axvspan(fa[0], fa[1], color="magenta", alpha=0.1)

                    # IG attributions
                    for f_idx, f_name in enumerate(group_features, start=start):
                        ax_ig.plot(
                            range(attr.shape[0]), attr[:, f_idx].numpy(), label=f_name
                        )
                    ax_ig.set_ylabel("Attribution", fontsize=10)
                    ax_ig.set_title(
                        f"{status.capitalize()} IG Features {start}-{end-1} - Sample {sample_idx} "
                        f"(True {class_map[label]}, Pred {class_map[pred]}) ({filename})",
                        fontsize=12,
                    )
                    ax_ig.grid(alpha=0.6)
                    ax_ig.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

                axes[-1].set_xlabel("Sequence Step", fontsize=12)
                plt.tight_layout()
                save_dir_full = paths[f"with_labels_{status}"]
                plt.savefig(join(save_dir_full, f"per_sample_with_labels_{status}_{class_map[label]}_{filename}_sample_{sample_idx}.tiff"), dpi=300)
                plt.close()

                # average IG per feature (sample)
                avg_attr = attr.mean(dim=0).numpy()
                sem_attr = stats.sem(attr.numpy(), axis=0)

                plt.figure(figsize=(12, 5))
                plt.bar(short_feature_cols, avg_attr, yerr=sem_attr, capsize=5)
                plt.xlabel("Feature", fontsize=12)
                plt.ylabel("Average Attribution", fontsize=12)
                plt.title(
                    f"{status.capitalize()} Average IG per Feature - Sample {sample_idx} "
                    f"(True {class_map[label]}, Pred {class_map[pred]}) ({filename})",
                    fontsize=14,
                )
                plt.xticks(rotation=45)
                plt.tight_layout()
                save_dir_avg = paths[f"averaged_{status}"]
                plt.savefig(join(save_dir_avg, f"per_sample_averaged_{status}_{class_map[label]}_{filename}_sample_{sample_idx}.tiff"), dpi=300)
                plt.close()

            sample_idx += 1

        if not USE_ALL_SAMPLES and sample_idx >= N_SAMPLES:
            break

# average IG per feature across all correct samples (with std)
all_attrs = np.stack(all_sample_agg_ig) # ( n_correct, d=20 )
cprint(f"all_attrs: {all_attrs.shape}, all_subject_ids: {len(all_subject_ids)}", "yellow")
all_avg_attr = np.mean(all_attrs, axis=0)
all_sem_attr = stats.sem(all_attrs, axis=0)

plt.figure(figsize=(12, 5))
plt.bar(short_feature_cols, all_avg_attr, yerr=all_sem_attr, capsize=5)
plt.xlabel("Feature", fontsize=12)
plt.ylabel("Average Attribution", fontsize=12)
plt.title(
    f"Average IG per Feature Across {len(all_sample_agg_ig)} Correct Samples",
    fontsize=14,
)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(join(paths["overall"], f"overall_averaged_correct_all_{len(all_sample_agg_ig)}.tiff"), dpi=300)
plt.close()

# per-class averages
for cls in [0, 1]:
    if len(classwise_igs[cls]) > 0:
        attrs_cls = np.stack(classwise_igs[cls])
        avg_attr_cls = np.mean(attrs_cls, axis=0)
        sem_attr_cls = stats.sem(attrs_cls, axis=0)

        plt.figure(figsize=(12, 5))
        plt.bar(short_feature_cols, avg_attr_cls, yerr=sem_attr_cls, capsize=5)
        plt.xlabel("Feature", fontsize=12)
        plt.ylabel("Average Attribution", fontsize=12)
        plt.title(
            f"Average IG per Feature Across {len(classwise_igs[cls])} Correct Samples ({class_map[cls]})",
            fontsize=14,
        )
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(join(paths["overall"], f"overall_averaged_correct_{class_map[cls]}_{len(classwise_igs[cls])}.tiff"), dpi=300)
        plt.close()
        
# features v tasks attribution matrix
tasks = sorted(set(all_task_ids))
cprint(f"Plotting feature vs task matrix for tasks {tasks}", "cyan")
assert len(all_task_ids) == all_attrs.shape[0]
all_task_ids = np.array(all_task_ids)
# save for statistical analysis
taskwise_attrs = {f"task{t}": all_attrs[all_task_ids == t] for t in tasks} # dict of ( n_samples_task, d=20 )
taskwise_subjects = {f"task{t}_subjects": np.array(all_subject_ids)[all_task_ids == t] for t in tasks}
np.savez(join(paths["overall"], f"attribution_tasks.npz"), **taskwise_attrs, **taskwise_subjects)

taskwise_attrs = np.stack([all_attrs[all_task_ids == t].mean(axis=0) for t in tasks]) # ( n_tasks, d=20 )
fig, ax = plt.subplots(figsize=(10, 6), tight_layout=True)
im = ax.imshow(taskwise_attrs, aspect='auto', cmap='viridis')
ax.set_xticks(np.arange(len(short_feature_cols)), labels=short_feature_cols, rotation=90)
ax.set_yticks(np.arange(len(tasks)), labels=[f"task{t}" for t in tasks])
ax.set_xlabel("Feature")
ax.set_ylabel("Task")
ax.set_title(f"Average {ATTRIBUTION} per Feature vs Task")
cbar = ax.figure.colorbar(im, ax=ax)
cbar.ax.set_ylabel("Attribution", rotation=-90, va="bottom")
fig.savefig(join(paths["overall"], f"overall_averaged_correct_feature_vs_task_matrix_{len(all_sample_agg_ig)}.tiff"), dpi=300)
plt.close()

df = pd.DataFrame(
    taskwise_attrs,
    index=[f"task{t}" for t in tasks],
    columns=short_feature_cols,
)
df.to_csv(join(paths["overall"], f"overall_averaged_correct_feature_vs_task_matrix_{len(all_sample_agg_ig)}.csv"))

split_igs.save_plots()

print(f"Plotted {len(all_sample_agg_ig)} / {sample_idx} samples with averaged IG per feature saved.")