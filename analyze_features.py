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

#TODO nb??

#path to model to analyze res from
model_path = '/home/ahadjiev/zebra-analysis/saved_models/ConvBlock_epoch20.pth'

with open("/home/ahadjiev/zebra-analysis/outputs/2025-08-12/17-37-54_ConvBlockputs/2025-08-12/17-37-54_ConvBlockputs/2025-08-12/17-37-54_ConvBlock/.hydra/config.yaml", "r") as file:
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

#model_path = os.path.join(SAVE_PATH, MODEL_NAME)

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


# attribution - how much did the feature contribute to the result??
def compute_attributions(model, input_tensor, target_class):
    baseline = torch.zeros_like(input_tensor)
    def forward_func(x):
        return model(x)[:, target_class]
    ig = IntegratedGradients(forward_func)
    attributions, delta = ig.attribute(input_tensor, baselines=baseline, return_convergence_delta=True)
    return attributions.squeeze(0).mean(dim=0).detach().cpu() #TODO expand, fig per sample

# first 100 sampkes
N_SAMPLES = 300
all_attr = []

with torch.no_grad():
    for x_batch, y_batch in test_loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        for i in range(x_batch.size(0)):
            input_tensor = x_batch[i].unsqueeze(0)
            label = y_batch[i].item()
            attr = compute_attributions(model, input_tensor, label)
            all_attr.append(attr)
            if len(all_attr) >= N_SAMPLES:
                break
        if len(all_attr) >= N_SAMPLES:
            break

#
mean_attr = torch.stack(all_attr).mean(dim=0).numpy()

np.save("mean_attr.npy", mean_attr)
np.save("feature_cols.npy", np.array(feature_cols))
print("Saved mean_attr.npy and feature_cols.npy")

'''
plt.figure(figsize=(14, 5))
bars = plt.bar(range(len(mean_attr)), mean_attr, color='skyblue', edgecolor='black')

plt.xticks(range(len(feature_cols)), feature_cols, rotation=45, ha="right", fontsize=9)
plt.title(f"Integrated Gradients: Avg Feature Attribution", fontsize=14)
plt.ylabel("Attribution Score", fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# highlight top features?? if true, do sorry
if False:
    top_k = 5
    top_indices = mean_attr.argsort()[-top_k:][::-1]
    for idx in top_indices:
        bars[idx].set_color('orange')

plt.tight_layout()
plt.savefig("plot_ig.png", dpi=300)
plt.close() 
'''