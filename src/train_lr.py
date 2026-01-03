import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.feature_extraction import FeatureHasher
from scipy.sparse import hstack, csr_matrix

# =====================
# 1. 配置与数据加载
# =====================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "day_4")

NROWS = 500_000  # 增加到50万行，数据量太小离散特征学不透
CHUNK_SIZE = 100_000

# 定义列索引
label_col = 0
dense_cols = list(range(1, 14))   # 数值特征 I1-I13
sparse_cols = list(range(14, 40)) # 类别特征 C1-C26

print("Loading data...")
# 使用 usecols 提速，只读我们需要的部分
df = pd.read_csv(DATA_PATH, sep="\t", header=None, nrows=NROWS)

y = df[label_col].values
X_dense = df[dense_cols].fillna(0)
X_sparse = df[sparse_cols].astype(str)

# =====================
# 2. 特征工程 (数值型)
# =====================
# 1. 先填充缺失值为 0 (或者一个代表中位数的常数)
X_dense = df[dense_cols].fillna(0)

# 2. 核心修复：处理负数！
# 将所有负数（通常是数据中的缺失标记 -1, -2）替换为 0
# 否则 log1p(-1) 会得到 -inf
X_dense[X_dense < 0] = 0

# 3. 再做对数变换
X_dense = np.log1p(X_dense)

# =====================
# 3. 训练/验证集划分
# =====================
# 先分集，再做统计/标准化，严防数据泄露
(X_dense_train, X_dense_val,
 X_sparse_train, X_sparse_val,
 y_train, y_val) = train_test_split(
    X_dense, X_sparse, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================
# 4. 标准化与稀疏编码
# =====================
# A. 数值特征标准化
scaler = StandardScaler()
X_dense_train = scaler.fit_transform(X_dense_train)
X_dense_val = scaler.transform(X_dense_val)

# B. 类别特征 Hash (FeatureHasher 效率远高于 OneHot)
# n_features 设为 2^18 左右可以平衡内存和碰撞率
hasher = FeatureHasher(n_features=2**18, input_type="string")

# 转换函数：将每一行转为 ["col_val", "col_val"] 格式
def prepare_sparse_features(df):
    return df.apply(lambda row: [f"{col}_{val}" for col, val in zip(df.columns, row)], axis=1)

print("Hashing sparse features...")
X_sparse_train_hashed = hasher.transform(prepare_sparse_features(X_sparse_train))
X_sparse_val_hashed = hasher.transform(prepare_sparse_features(X_sparse_val))

# =====================
# 5. 特征拼接 (关键点)
# =====================
# 将 Dense (标准化后的) 和 Sparse (Hash后的) 横向拼接到一起
X_train_final = hstack([csr_matrix(X_dense_train), X_sparse_train_hashed])
X_val_final = hstack([csr_matrix(X_dense_val), X_sparse_val_hashed])

# =====================
# 6. 模型训练与评估
# =====================
# 使用 LogisticRegression，设置 solver 为 'saga' 或 'lbfgs' 以支持大规模稀疏矩阵
model = LogisticRegression(
    max_iter=500,
    n_jobs=-1,
    solver='lbfgs',
    verbose=1
)

print(f"Final training set shape: {X_train_final.shape}")
print("Training model...")
model.fit(X_train_final, y_train)

# 预测概率
val_pred = model.predict_proba(X_val_final)[:, 1]

# 评价
auc = roc_auc_score(y_val, val_pred)
loss = log_loss(y_val, val_pred)

print("\n" + "="*30)
print(f"Validation AUC: {auc:.4f}")
print(f"Validation LogLoss: {loss:.4f}")
print("="*30)