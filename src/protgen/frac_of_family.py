import pandas as pd

df = pd.read_csv("data/train.csv")

counts = df["family"].value_counts()
print(counts)

target_family = "HU"
print(f"Count for {target_family}: {counts.get(target_family, 0)}")