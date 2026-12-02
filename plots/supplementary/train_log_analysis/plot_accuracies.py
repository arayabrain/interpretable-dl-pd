import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "Multi_Stroke_vs_Single_Stroke_Accuracy.csv"
OUT_PATH = BASE_DIR / "Multi_Stroke_vs_Single_Stroke_Accuracy.png"

df = pd.read_csv(CSV_PATH)

steps = df.index.values

fig, ax = plt.subplots(figsize=(12, 6.5))
ax.plot(steps, df["Multi Stroke"], color="tab:blue", label="Multi Stroke", linewidth=1.2)
ax.plot(steps, df["Single Stroke"], color="tab:orange", label="Single Stroke", linewidth=1.2)

ax.set_title("Multi Stroke vs Single Stroke")
ax.set_xlabel("Step")
ax.set_ylabel("Test Accuracy")
ax.set_xlim(0, 200)
ax.set_ylim(0.5, 1.0)
ax.grid(True, color="lightgray", linewidth=0.7)
ax.legend(loc="upper right")

plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_PATH}")
