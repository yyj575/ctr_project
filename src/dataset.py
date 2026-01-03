import os
import pickle
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader


class CTRDataset(Dataset):
    def __init__(self, x_dense, x_sparse_indices, y):
        self.x_dense = torch.tensor(x_dense, dtype=torch.float32)
        self.x_sparse_indices = torch.tensor(x_sparse_indices, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self): return len(self.y)

    def __getitem__(self, index):
        return self.x_dense[index], self.x_sparse_indices[index], self.y[index]


def get_dataloader(x_dense, x_sparse, y, batch_size=1024, shuffle=True):
    dataset = CTRDataset(x_dense, x_sparse, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# --- 核心融合 Hash 函数 ---
def get_filtered_hash_indices(df_sparse, n_features_base, cutoff=10):
    """
    融合逻辑：频次统计 + 低频归类 + 物理隔离哈希
    """
    num_samples, num_fields = df_sparse.shape
    indices = np.zeros((num_samples, num_fields), dtype=np.int64)

    for col_idx, col in enumerate(df_sparse.columns):
        # 1. 统计频次并过滤低频
        counts = df_sparse[col].value_counts()
        rare_values = set(counts[counts < cutoff].index)

        # 2. 映射：低频词统一为 "rare"，减少空间占用
        col_vals = df_sparse[col].apply(lambda x: "rare" if x in rare_values else str(x)).tolist()

        # 3. 物理隔离 Hash
        for row_idx, val in enumerate(col_vals):
            h = hashlib.md5(val.encode('utf-8')).hexdigest()
            h_int = int(h[-16:], 16)
            local_idx = (h_int % (n_features_base - 1)) + 1
            indices[row_idx, col_idx] = col_idx * n_features_base + local_idx

    return indices


def load_ctr_data(BASE_DIR, n_features_base=2 ** 17, nrows=500000, force_reprocess=False, cutoff=10):
    cache_path = os.path.join(BASE_DIR, "data", "processed", f"ctr_refined_{nrows}_{n_features_base}.pkl")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    if not force_reprocess and os.path.exists(cache_path):
        print(f"✅ 加载融合版缓存: {cache_path}")
        with open(cache_path, "rb") as f: return pickle.load(f)

    print("🚀 开始融合预处理 (Log变换 + 频次过滤)...")
    raw_path = os.path.join(BASE_DIR, "data", "raw", "day_4")  # 请确保路径正确

    # 1. 读取数据
    # Criteo: 0:Label, 1-13:Dense, 14-39:Sparse
    cols = ['label'] + [f'I{i}' for i in range(1, 14)] + [f'C{i}' for i in range(1, 27)]
    df = pd.read_csv(raw_path, sep='\t', header=None, names=cols, nrows=nrows)

    # 2. Dense 处理: Log(1+x) + 归一化
    dense_cols = [f'I{i}' for i in range(1, 14)]
    for col in dense_cols:
        df[col] = df[col].apply(lambda x: np.log(x + 1) if x > -1 else 0)
        df[col] = (df[col] - df[col].mean()) / (df[col].std() + 1e-8)

    # 3. 构造全稀疏阵列 (用于索引)
    # 离散化 Dense 作为特征补充
    X_dense_bin = pd.DataFrame()
    for col in dense_cols:
        X_dense_bin[col] = pd.qcut(df[col], q=20, labels=False, duplicates='drop').astype(str)

    X_sparse = df[[f'C{i}' for i in range(1, 27)]].fillna("nan").astype(str)
    X_all_sparse = pd.concat([X_dense_bin, X_sparse], axis=1)

    # 4. 划分
    y = df['label'].values
    (X_train_dense, X_val_dense,
     X_train_raw, X_val_raw,
     y_train, y_val) = train_test_split(df[dense_cols].values, X_all_sparse, y, test_size=0.2, stratify=y)

    # 5. 执行融合 Hash
    train_sparse = get_filtered_hash_indices(X_train_raw, n_features_base, cutoff)
    val_sparse = get_filtered_hash_indices(X_val_raw, n_features_base, cutoff)

    res = (X_train_dense, X_val_dense, train_sparse, val_sparse,
           y_train, y_val, X_all_sparse.shape[1], X_all_sparse.shape[1] * n_features_base)

    with open(cache_path, "wb") as f:
        pickle.dump(res, f)
    return res