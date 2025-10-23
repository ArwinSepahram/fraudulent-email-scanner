# Author: Arwin Sepahram 
#Date last edited: August 1
import pandas as pd
import matplotlib.pyplot as plt
import pathlib, os

# load cleaned CSV 
df = pd.read_csv("Updated_phish_data.csv").rename(columns=str.lower)
df = df[["text", "label"]]          

# bar-plot of class counts
counts = df["label"].value_counts()  

plt.figure(figsize=(6,5))
bars = plt.bar(counts.index, counts.values, color="steelblue")

for bar, val in zip(bars, counts.values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        val + max(counts.values) * 0.01,   # a little above the bar
        f"{val:,}",                        # e.g., 4,829
        ha="center",
        va="bottom",
        fontsize=10
    )

plt.title("Class distribution after preparing data")
plt.ylabel("Message count")
plt.tight_layout()

# save into reports/ for the PDF
pathlib.Path("Visualizations").mkdir(exist_ok=True)
plt.savefig("Visualizations/class_balance.png", dpi=150)
print("Saved: class_balance.png")
