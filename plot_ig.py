import numpy as np
import matplotlib.pyplot as plt

mean_attr = np.load("mean_attr.npy")
feature_cols = np.load("feature_cols.npy")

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
