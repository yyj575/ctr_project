import os
import pandas as pd

# 假设路径不变
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "day_4")

CHUNK_SIZE = 100_000


def analyze_basic_stats_optimized(path):
    total_rows = 0
    pos_cnt = 0

    # 优化 1: 只读取前 10 列进行分析（根据你的需求调整）
    # 假设第 0 列是 Label，1-9 列是我们要统计缺失率的特征
    target_cols = list(range(10))

    missing_counter = None

    print("开始读取数据...")

    # 优化 2: 使用 na_values 处理空字符串，这样就不用 (chunk == "") 了
    # 优化 3: 指定 engine='c' 和 low_memory=False 提速
    reader = pd.read_csv(
        path,
        sep="\t",
        header=None,
        chunksize=CHUNK_SIZE,
        usecols=target_cols,
        na_values=["", " ", "NA", "NULL"],
        engine='c'
    )

    for i, chunk in enumerate(reader):
        # 第 0 列是 label
        labels = chunk.iloc[:, 0]
        pos_cnt += (labels == 1).sum()
        total_rows += len(chunk)

        # 优化 4: 直接统计 isnull()，这在 Pandas 里是向量化操作，极快
        missing_per_col = chunk.isnull().sum()

        if missing_counter is None:
            missing_counter = missing_per_col
        else:
            missing_counter += missing_per_col

        # 每处理 100 万行打印一次进度
        if (i + 1) % 10 == 0:
            print(f"已处理 {(i + 1) * CHUNK_SIZE / 1_000_000:.1f} M 行...")

    print("\n========== 基本统计 ==========")
    print(f"总样本数: {total_rows}")
    print(f"正样本数: {pos_cnt}")
    print(f"负样本数: {total_rows - pos_cnt}")
    print(f"CTR: {pos_cnt / total_rows:.6f}" if total_rows > 0 else "N/A")

    print("\n========== 缺失率（所选列）==========")
    for col_idx in target_cols:
        rate = missing_counter[col_idx] / total_rows
        print(f"Column {col_idx}: missing rate = {rate:.4f}")


if __name__ == "__main__":
    if os.path.exists(DATA_PATH):
        analyze_basic_stats_optimized(DATA_PATH)
    else:
        print(f"文件不存在: {DATA_PATH}")