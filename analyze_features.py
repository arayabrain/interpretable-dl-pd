import os, sys
import torch
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import yaml
from captum.attr import IntegratedGradients, NoiseTunnel
from tqdm import tqdm
from termcolor import cprint

from dataloader import get_dataloaders
from models import (
    LSTMClassifier,
    LSTMAttentionClassifier,
    BiLSTMAttentionClassifier,
    TransformerClassifier,
    LSTMCNNClassifier,
    ConvBlockClassifier
)

plt.rcParams["font.family"] = "Source Han Code JP"

USE_ALL_SAMPLES = True # False
N_SAMPLES = 100 # only used if USE_ALL_SAMPLES is False
PLOT_EVERY_N = 5 # plot every N-th sample; use 1 or "all" to plot all

# path to model to analyze res from
model_path = 'saved_models/ConvBlockClassifier_MLP_dropout4_droptask1114_epoch250.pth'
config_path = "outputs/config.yaml"

#org plots
path_res = "IG_plots"
paths = {
    "with_labels_correct": os.path.join(path_res, "per_sample_with_labels_correct"),
    "with_labels_incorrect": os.path.join(path_res, "per_sample_with_labels_incorrect"),
    "averaged_correct": os.path.join(path_res, "per_sample_averaged_correct"),
    "averaged_incorrect": os.path.join(path_res, "per_sample_averaged_incorrect"),
    "overall": os.path.join(path_res, "overall_averaged"),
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
MODEL_NAME = config["model_name"]
MODEL_TYPE = config.get("model_type", "lstmcnn") 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ConvBlockClassifier(input_dim=len(feature_cols), hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

_, test_loader = get_dataloaders(
    root_dir="./data",
    feature_cols=feature_cols,
    # seq_len=SEQ_LEN,
    batch_size=BATCH_SIZE,
    test_ratio=TEST_RATIO
)

class_map = {0: "CTL", 1: "PD"}

#prevent bug with long feat names
def truncate_name(name, maxlen=10):
    return name if len(name) <= maxlen else name[:maxlen] + "..."

short_feature_cols = [truncate_name(f) for f in feature_cols]

# attribution - how much did the feature contribute to the result?
def compute_attributions(model, input_tensor, target_class):
    integrated_gradients = IntegratedGradients(model)
    integrated_gradients_nt = NoiseTunnel(integrated_gradients)
    attributions = integrated_gradients_nt.attribute(
        input_tensor,
        nt_samples=10,
        nt_type="smoothgrad_sq",
        target=target_class,
        # n_steps=200,
    )
    return attributions.squeeze(0).detach().cpu()  # shape seq, features

sample_idx = 0
all_sample_ig = []
all_sample_avg_ig = []
classwise_igs = {0: [], 1: []}

with torch.no_grad():
    for x_batch, y_batch, file_batch in tqdm(test_loader): # x_batch ( b, t, d=20 )
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        outputs = model(x_batch)
        preds = torch.argmax(outputs, dim=1)

        for i in range(x_batch.size(0)):

            if not USE_ALL_SAMPLES and sample_idx >= N_SAMPLES:
                break

            label = y_batch[i].item()
            pred = preds[i].item()
            input_tensor = x_batch[i].unsqueeze(0) # ( 1, t, d=20 )
            attr = compute_attributions(model, input_tensor, pred) # ( t, d=20 )
            
            valid_steps = torch.logical_not(input_tensor[0, :, 0] == 0) # ( t, )

            attr = attr[valid_steps.cpu()] # ( t_valid, d=20 )
            input_tensor = input_tensor[:, valid_steps, :] # ( 1, t_valid, d=20 )

            correct = (pred == label)
            status = "correct" if correct else "incorrect"

            filename = file_batch[i]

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
                        )
                    ax_input.set_ylabel("Input Value", fontsize=10)
                    ax_input.set_title(f"Input Features {start}-{end-1} - Sample {sample_idx} ({filename})", fontsize=12)
                    ax_input.grid(alpha=0.6)
                    ax_input.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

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
                plt.savefig(os.path.join(save_dir_full, f"per_sample_with_labels_{status}_{class_map[label]}_{filename}_sample_{sample_idx}.jpg"), dpi=300)
                plt.close()

                # average IG per feature (sample)
                avg_attr = attr.mean(dim=0).numpy()
                std_attr = attr.std(dim=0).numpy()
                # max_attr = attr.max(dim=0).values.numpy()

                plt.figure(figsize=(12, 5))
                plt.bar(short_feature_cols, avg_attr, yerr=std_attr, capsize=5)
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
                plt.savefig(os.path.join(save_dir_avg, f"per_sample_averaged_{status}_{class_map[label]}_{filename}_sample_{sample_idx}.jpg"), dpi=300)
                plt.close()

            # accumulate for averages (all samples, independent of plotting)
            if correct:
                all_sample_ig.append(attr.numpy())
                # all_sample_avg_ig.append(attr.mean(dim=0).numpy())
                # classwise_igs[label].append(attr.mean(dim=0).numpy())
                all_sample_avg_ig.append(attr.max(dim=0).values.numpy())
                classwise_igs[label].append(attr.max(dim=0).values.numpy())

            sample_idx += 1

        if not USE_ALL_SAMPLES and sample_idx >= N_SAMPLES:
            break

# average IG per feature across all correct samples (with std)
# all_attrs = np.stack(all_sample_avg_ig) # ( n_correct, d=20 )
all_attrs = np.concatenate(all_sample_ig, axis=0) # ( total timesteps of correct samples, d=20 )
cprint(f"all_attrs: {all_attrs.shape}", "yellow")
all_avg_attr = np.mean(all_attrs, axis=0)
all_std_attr = np.std(all_attrs, axis=0)
all_sem_attr = stats.sem(all_attrs, axis=0)

plt.figure(figsize=(12, 5))
plt.bar(short_feature_cols, all_avg_attr, yerr=all_sem_attr, capsize=5)
plt.xlabel("Feature", fontsize=12)
plt.ylabel("Average Attribution", fontsize=12)
plt.title(
    f"Average IG per Feature Across {len(all_sample_avg_ig)} Correct Samples",
    fontsize=14,
)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(paths["overall"], f"overall_averaged_correct_all_{len(all_sample_avg_ig)}.jpg"), dpi=300)
plt.close()

# per-class averages
for cls in [0, 1]:
    if len(classwise_igs[cls]) > 0:
        attrs_cls = np.stack(classwise_igs[cls])
        avg_attr_cls = np.mean(attrs_cls, axis=0)
        std_attr_cls = np.std(attrs_cls, axis=0)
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
        plt.savefig(os.path.join(paths["overall"], f"overall_averaged_correct_{class_map[cls]}_{len(classwise_igs[cls])}.jpg"), dpi=300)
        plt.close()

print(f"Plotted {sample_idx} samples ({len(all_sample_avg_ig)} correct) with averaged IG per feature saved.")