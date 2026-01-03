import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "day_4")

print("Reading from:", DATA_PATH)

df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    nrows=100_000   # 只读 10 万行
)

print(df.head())
print("Shape:", df.shape)
