import os
import sys
import hashlib
import numpy as np
import pandas as pd
import warnings

# 忽略 pandas 的一些警告
warnings.filterwarnings('ignore')


# ---------------------------------------------------------
# 1. 核心 Hash 逻辑 (V3 版本 - 必须与 dataset.py 保持一致)
# ---------------------------------------------------------
def stable_hash_v3(val, col_idx, n_features_base):
    """
    V3: 物理隔离 + MD5 均匀打散
    """
    val_str = str(val).encode('utf-8')
    h = hashlib.md5(val_str).hexdigest()
    h_int = int(h[-16:], 16)

    # 映射到当前字段的基础空间内 [1, base-1]
    local_idx = (h_int % (n_features_base - 1)) + 1

    # 加上字段偏移量
    global_idx = col_idx * n_features_base + local_idx
    return global_idx


# ---------------------------------------------------------
# 2. 冲突分析函数
# ---------------------------------------------------------
def analyze_collisions(df, dense_cols, sparse_cols, n_features_base):
    print(f"\n🔍 正在测试 Hash Base = 2^{int(np.log2(n_features_base))} ({n_features_base})")
    print("-" * 60)

    results = []

    # 为了模拟真实情况，我们需要对每一列进行 Hash
    # 注意：这里我们只关心“字段内部”的冲突，因为 V3 保证了字段间绝对无冲突

    all_cols = dense_cols + sparse_cols

    for col_idx, col_name in enumerate(all_cols):
        # 获取该列的所有原始值
        raw_values = df[col_name].astype(str).values

        # 计算 Hash 值
        # 向量化处理太麻烦，这里为了演示逻辑清晰，直接列表推导
        hashed_values = [stable_hash_v3(v, col_idx, n_features_base) for v in raw_values]

        # 统计唯一值
        num_raw_unique = len(set(raw_values))
        num_hashed_unique = len(set(hashed_values))

        # 计算冲突率：(原始 - Hash) / 原始
        # 比如原始有 100 个不同 ID，Hash 后只剩 95 个，说明 5 个被挤掉了，冲突率 5%
        if num_raw_unique > 0:
            conflict_rate = (num_raw_unique - num_hashed_unique) / num_raw_unique
        else:
            conflict_rate = 0.0

        status = "✅"
        if conflict_rate > 0.05:
            status = "❌ (严重)"
        elif conflict_rate > 0.01:
            status = "⚠️ (偏高)"

        results.append({
            "Field": col_name,
            "Type": "Dense(Bin)" if col_name in dense_cols else "Sparse",
            "Raw Unique": num_raw_unique,
            "Hashed Unique": num_hashed_unique,
            "Conflict Rate": f"{conflict_rate * 100:.4f}%",
            "Status": status,
            "_rate_val": conflict_rate  # 用于排序
        })

    # 转为 DataFrame 展示
    res_df = pd.DataFrame(results)

    # 打印高风险字段
    print(res_df.drop(columns=["_rate_val"]).to_string(index=False))

    avg_conflict = res_df["_rate_val"].mean()
    max_conflict = res_df["_rate_val"].max()

    print("-" * 60)
    print(f"📊 总结: 平均冲突率 {avg_conflict * 100:.4f}% | 最高冲突率 {max_conflict * 100:.4f}%")

    if max_conflict > 0.05:
        print("💡 建议: 最大的 Base 还是不够，建议将 n_features_base 增大到 2^20 或 2^21")
    elif max_conflict > 0.01:
        print("💡 建议: 冲突率尚可，如果是 DeepFM 这种敏感模型，建议稍微调大 Base")
    else:
        print("💡 建议: 完美！Hash 空间非常充足。")

    return res_df


# ---------------------------------------------------------
# 3. 主程序
# ---------------------------------------------------------
def main():
    # --- 配置路径 ---
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "day_4")  # 确保这个路径正确！

    # 尝试导入 utils，如果不在同一个文件夹可能需要调整 sys.path
    try:
        from utils import get_feature_info
    except ImportError:
        # 如果找不到，就手动定义 Criteo 的列名
        print("⚠️ 没找到 utils.py，使用默认 Criteo 列定义")
        label_col = "label"
        dense_cols = [f"I{i}" for i in range(1, 14)]
        sparse_cols = [f"C{i}" for i in range(1, 27)]
    else:
        label_col, dense_cols, sparse_cols = get_feature_info()

    # --- 1. 加载一小部分数据进行测试 (比如 20万行) ---
    print(f"🚀 加载数据: {DATA_PATH} (Reading top 200,000 rows)...")
    try:
        df = pd.read_csv(DATA_PATH, sep="\t", header=None, nrows=200000)
    except FileNotFoundError:
        print(f"❌ 错误: 找不到文件 {DATA_PATH}")
        return

    # 给列名赋值，方便处理
    df.columns = [label_col] + dense_cols + sparse_cols

    # --- 2. 模拟预处理 (必须做，否则 Dense 列的基数是无限大) ---
    print("🔨 执行预处理 (分桶 + 字符串化)...")

    # 处理 Dense：分桶
    for col in dense_cols:
        df[col] = df[col].fillna(0)
        # 模拟 dataset.py 中的 pd.qcut(q=20)
        df[col] = pd.qcut(df[col], q=20, labels=False, duplicates='drop').astype(str)
        df[col] = f"I{col}_" + df[col]  # 加前缀

    # 处理 Sparse
    for col in sparse_cols:
        df[col] = df[col].fillna("-1").astype(str)  # 填充缺失值
        df[col] = f"C{col}_" + df[col]

    # --- 3. 对比测试不同的 Base ---
    # 我们测试两个档位：
    # 2^16 = 65536 (比较节省内存)
    # 2^18 = 262144 ( dataset.py 里的默认值)
    # 2^20 = 1048576 (高配)

    bases_to_test = [2 ** 16, 2 ** 18, 2 ** 20]

    for base in bases_to_test:
        analyze_collisions(df, dense_cols, sparse_cols, n_features_base=base)
        print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()