import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_dense_features(df, dense_cols):
    """
    处理数值特征：填充缺失、处理负值、Log变换
    """
    X_dense = df[dense_cols].copy()
    # 1. 填充缺失值
    X_dense = X_dense.fillna(0)
    # 2. 处理负数（Criteo中-1, -2常表示缺失）
    X_dense[X_dense < 0] = 0
    # 3. 对数变换压制长尾分布
    X_dense = np.log1p(X_dense)
    return X_dense

def get_feature_info():
    """
    统一管理列索引，防止在不同脚本里写错
    """
    label_col = 0
    dense_cols = list(range(1, 14))
    sparse_cols = list(range(14, 40))
    return label_col, dense_cols, sparse_cols

def convert_to_indices(df, sparse_cols):
    """
    将稀疏特征转为用于 FeatureHasher 或 Embedding 的字符串格式
    """
    # 这里的技巧是：把列名和值拼在一起，防止不同列的相同取值混淆
    # 例如：'C1_abc' 和 'C2_abc' 是两个特征
    return df[sparse_cols].apply(
        lambda row: [f"{col}_{val}" for col, val in zip(sparse_cols, row)],
        axis=1
    )
def bucketize_dense(df, dense_cols, n_bins=100):
    """
        将稠密特征分桶
    """
    df_bucket = df[dense_cols].copy()
    for col in dense_cols:
        # 使用等频分桶，确保每个 ID 都有足够的样本学习
        df_bucket[col] = pd.qcut(df[col], q=n_bins, labels=False, duplicates='drop')
    return df_bucket