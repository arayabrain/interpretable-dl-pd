import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import yaml
from captum.attr import IntegratedGradients

from dataloader import get_dataloaders
from models import (
    LSTMClassifier,
    LSTMAttentionClassifier,
    BiLSTMAttentionClassifier,
    TransformerClassifier,
    LSTMCNNClassifier,
    ConvBlockClassifier
)

#path to model to analyze res from
model_path = '/home/ahadjiev/zebra-analysis/saved_models_old/ConvBlock_epoch20.pth'
config_path = "/home/ahadjiev/zebra-analysis/outputs/2025-08-12/17-37-54_ConvBlockputs/2025-08-12/17-37-54_ConvBlockputs/2025-08-12/17-37-54_ConvBlock/.hydra/config.yaml"

path_res = "IG_plots"
os.makedirs(path_res, exist_ok=True)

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

model = ConvBlockClassifier(input_dim=len(feature_cols), hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES) #EDIT
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

_, test_loader = get_dataloaders(
    root_dir="./data",
    feature_cols=feature_cols,
    seq_len=SEQ_LEN,
    batch_size=BATCH_SIZE,
    test_ratio=TEST_RATIO
)

# attribution - how much did the feature contribute to the result?
def compute_attributions(model, input_tensor, target_class):
    baseline = torch.zeros_like(input_tensor)
    def forward_func(x):
        return model(x)[:, target_class]
    ig = IntegratedGradients(forward_func)
    attributions, delta = ig.attribute(input_tensor, baselines=baseline, return_convergence_delta=True)
    # shape seq, features
    return attributions.squeeze(0).detach().cpu()

# first n sampkes
N_SAMPLES = 500
sample_idx = 0
all_sample_avg_ig = []

with torch.no_grad():
    for x_batch, y_batch in test_loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device) #input, label
        for i in range(x_batch.size(0)):
            if sample_idx >= N_SAMPLES:
                break
            input_tensor = x_batch[i].unsqueeze(0)
            label = y_batch[i].item()
            attr = compute_attributions(model, input_tensor, label)  #seqlen, features

            #sequence plot
            plt.figure(figsize=(16, 6))
            for f_idx, f_name in enumerate(feature_cols):
                plt.plot(range(SEQ_LEN), attr[:, f_idx].numpy(), label=f_name)
            plt.xlabel("Sequence Step", fontsize=12)
            plt.ylabel("Attribution", fontsize=12)
            plt.title(f"Integrated Gradients - Sample {sample_idx} (Class {label})", fontsize=14)
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
            plt.grid(alpha=0.6)
            plt.tight_layout()
            plt.savefig(f"{path_res}/IG_sample_{sample_idx}.png", dpi=300)
            plt.close()

            #average IG per feature (sample)
            avg_attr_per_feature = attr.sum(dim=0).numpy()
            all_sample_avg_ig.append(avg_attr_per_feature)

            plt.figure(figsize=(12, 5))
            plt.bar(feature_cols, avg_attr_per_feature)
            plt.xlabel("Feature", fontsize=12)
            plt.ylabel("Average Attribution", fontsize=12)
            plt.title(f"Average IG per Feature - Sample {sample_idx} (Class {label})", fontsize=14)
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(f"{path_res}/IG_avg_per_feature_sample_{sample_idx}.png", dpi=300)
            plt.close()

            sample_idx += 1
        if sample_idx >= N_SAMPLES:
            break

#average IG per feature across all samples
all_avg_attr = np.mean(np.stack(all_sample_avg_ig), axis=0)
plt.figure(figsize=(12, 5))
plt.bar(feature_cols, all_avg_attr)
plt.xlabel("Feature", fontsize=12)
plt.ylabel("Average Attribution", fontsize=12)
plt.title(f"Average IG per Feature Across {N_SAMPLES} Samples", fontsize=14)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"{path_res}/IG_avg_per_feature_all_{N_SAMPLES}_samples.png", dpi=300)
plt.close()

print(f"Plotted {sample_idx} samples with averaged IG per feature saved.")