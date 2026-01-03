import torch
import torch.nn as nn


class FMModel(nn.Module):
    def __init__(self, num_features, k, dropout_p=0.2):
        super(FMModel, self).__init__()
        self.k = k
        self.num_features = num_features

        self.w = nn.Embedding(num_features, 1, padding_idx=0)
        self.v = nn.Embedding(num_features, k, padding_idx=0)
        self.bias = nn.Parameter(torch.zeros(1))
        self.dropout = nn.Dropout(p=dropout_p)

        nn.init.xavier_uniform_(self.v.weight)
        nn.init.zeros_(self.w.weight)

    def forward(self, x_indices, x_dense_values):
        """
        x_indices: [B, 39] (13个dense_bin + 26个sparse)
        x_dense_values: [B, 13] (原始连续值)
        """
        batch_size = x_indices.size(0)
        num_fields = x_indices.size(1)  # 应该是 39

        # --- 1. 构造全量的特征权重向量 (x_values) ---
        # 前13个字段使用原始dense值，后26个字段作为类别特征，其值默认为 1.0
        ones = torch.ones(batch_size, num_fields - x_dense_values.size(1), device=x_indices.device)
        x_all_values = torch.cat([x_dense_values, ones], dim=1)  # [B, 39]

        # --- 一阶项 ---
        w_emb = self.w(x_indices).squeeze(-1)  # [B, 39]
        linear_part = torch.sum(w_emb * x_all_values, dim=1, keepdim=True)  # [B, 1]

        # --- 二阶项 ---
        v_emb = self.v(x_indices)  # [B, 39, K]
        vx = v_emb * x_all_values.unsqueeze(-1)  # [B, 39, K]

        sum_vx = torch.sum(vx, dim=1)  # [B, K]
        sum_vx_square = torch.pow(sum_vx, 2)

        vx_square = torch.pow(vx, 2)
        square_sum_vx = torch.sum(vx_square, dim=1)

        interaction_part = 0.5 * torch.sum(sum_vx_square - square_sum_vx, dim=1, keepdim=True)
        interaction_part = self.dropout(interaction_part)

        return linear_part + interaction_part + self.bias


class DeepFMModel(nn.Module):
    def __init__(self, num_features, num_fields, k=8, hidden_dims=[64, 32], dropout_p=0.5):
        super(DeepFMModel, self).__init__()
        self.num_features = num_features
        self.num_fields = num_fields  # 39
        self.k = k

        self.v = nn.Embedding(num_features, k, padding_idx=0)
        self.w = nn.Embedding(num_features, 1, padding_idx=0)
        self.bias = nn.Parameter(torch.zeros(1))

        # DNN 部分
        input_dim = num_fields * k
        layers = []
        curr_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(curr_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout_p))
            curr_dim = h_dim
        self.dnn = nn.Sequential(*layers)
        self.dnn_out = nn.Linear(curr_dim, 1)

        nn.init.xavier_uniform_(self.v.weight)
        nn.init.zeros_(self.w.weight)

    def forward(self, x_indices, x_dense_values):
        batch_size = x_indices.size(0)

        # 构造对齐的 x_values [B, 39]
        ones = torch.ones(batch_size, self.num_fields - x_dense_values.size(1), device=x_indices.device)
        x_all_values = torch.cat([x_dense_values, ones], dim=1)

        # --- FM 1阶 ---
        w_emb = self.w(x_indices).squeeze(-1)
        linear_part = torch.sum(w_emb * x_all_values, dim=1, keepdim=True)

        # --- FM 2阶 ---
        v_emb = self.v(x_indices)
        vx = v_emb * x_all_values.unsqueeze(-1)

        sum_vx = torch.sum(vx, dim=1)
        sum_vx_square = torch.pow(sum_vx, 2)
        square_sum_vx = torch.sum(torch.pow(vx, 2), dim=1)
        interaction_part = 0.5 * torch.sum(sum_vx_square - square_sum_vx, dim=1, keepdim=True)

        # --- DNN ---
        dnn_in = vx.reshape(batch_size, -1)  # [B, 39*K]
        dnn_output = self.dnn_out(self.dnn(dnn_in))

        return linear_part + interaction_part + dnn_output + self.bias