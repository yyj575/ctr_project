# train.py
import os
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, log_loss

# 导入改造后的dataset和模型
from dataset import load_ctr_data, get_dataloader
from fm_model import FMModel, DeepFMModel


def train():
    # ---------------------
    # 1. 超参数 (已优化)
    # ---------------------
    MODEL_TYPE = "DeepFM"  # "FM" / "DeepFM"
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt_dir = os.path.join(BASE_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 根据 Hash 测试结果，提升到 2**20 解决冲突
    N_FEATURES_BASE = 2 ** 17

    # 因为总特征空间变大了，K可以适当减小或者维持16，显存够就16
    K = 16
    BATCH_SIZE = 2048
    EPOCHS = 15
    LEARNING_RATE = 0.0003
    WEIGHT_DECAY = 1e-5  # 增加一点正则化
    DROPOUT_P = 0.2
    NROWS = 500000

    # ---------------------
    # 2. 加载数据 (修正了变量名接收顺序)
    # ---------------------
    # 注意这里必须严格匹配 dataset.load_ctr_data 的返回顺序：
    # dense_train, dense_val, sparse_train, sparse_val, ...
    (train_dense, val_dense,
     train_sparse, val_sparse,
     y_train, y_val,
     num_fields, total_features) = load_ctr_data(
        BASE_DIR=BASE_DIR,
        n_features_base=N_FEATURES_BASE,
        nrows=NROWS,
        force_reprocess=False,  # 第一次运行融合版务必 True
        cutoff=10  # 过滤掉出现次数少于 10 次的特征噪声
    )

    # ---------------------
    # 3. 模型初始化
    # ---------------------
    # 这里的 num_features 对应 Embedding 的总大小
    if MODEL_TYPE == "FM":
        model = FMModel(num_features=total_features + 1, k=K, dropout_p=DROPOUT_P).to(DEVICE)
        save_name = "fm_best.pth"
    else:
        model = DeepFMModel(
            num_features=total_features + 1,
            num_fields=num_fields,
            k=K,
            hidden_dims=[256, 128, 64],
            dropout_p=DROPOUT_P
        ).to(DEVICE)
        save_name = "deepfm_best.pth"

    MODEL_SAVE_PATH = os.path.join(ckpt_dir, save_name)

    # ---------------------
    # 4. 训练逻辑
    # ---------------------
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_auc = 0.0
    patience = 3
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        # 修正 DataLoader 传参：dense 在前，sparse 在后
        train_loader = get_dataloader(train_dense, train_sparse, y_train, BATCH_SIZE, shuffle=True)

        for i, (x_dense, x_sparse, y_batch) in enumerate(train_loader):
            x_dense, x_sparse, y_batch = x_dense.to(DEVICE), x_sparse.to(DEVICE), y_batch.to(DEVICE)

            # 模型的 forward 参数通常是 (sparse_indices, dense_values)
            # 请确保你的 FMModel 签名是 forward(self, x_sparse, x_dense)
            y_logits = model(x_sparse, x_dense)
            loss = criterion(y_logits.view(-1), y_batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            if (i + 1) % 20 == 0:
                print(
                    f"Epoch [{epoch + 1}/{EPOCHS}], Step [{i + 1}/{len(train_loader)}], Loss: {total_loss / (i + 1):.4f}")

        scheduler.step()

        # 验证
        model.eval()
        all_preds, all_labels = [], []
        val_loader = get_dataloader(val_dense, val_sparse, y_val, BATCH_SIZE, shuffle=False)
        with torch.no_grad():
            for x_dense, x_sparse, y_batch in val_loader:
                x_dense, x_sparse = x_dense.to(DEVICE), x_sparse.to(DEVICE)
                y_prob = torch.sigmoid(model(x_sparse, x_dense)).view(-1).cpu().numpy()
                all_preds.extend(y_prob)
                all_labels.extend(y_batch.numpy())

        auc = roc_auc_score(all_labels, all_preds)
        print(f"\n--- Epoch {epoch + 1} - AUC: {auc:.4f} ---")

        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✅ 最佳模型已保存!")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    print(f"🏁 训练完成，最佳AUC: {best_auc:.4f}")


if __name__ == "__main__":
    train()