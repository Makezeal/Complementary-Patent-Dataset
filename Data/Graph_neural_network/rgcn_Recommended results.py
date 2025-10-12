# -*- coding:utf-8 -*-

import os
import sys
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.transforms import ToUndirected, RandomLinkSplit
from torch_geometric.nn import RGCNConv
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, \
    f1_score, roc_curve
from pytorchtools import EarlyStopping
import copy
import pandas as pd

# 固定随机种子
seed = 5
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

root_path = os.path.abspath(os.path.dirname(os.getcwd()))
sys.path.append(root_path)

processed_dir = os.path.join(root_path, 'data', 'USPTO', 'hetero_data')
data = torch.load(os.path.join(processed_dir, 'hetero_data_time_SBERT.pt'))

print('edge_types', data.edge_types)

print(data)
# 转换为同构图
graph = data.to_homogeneous().to(device)
print(graph)

# 设置为无向图
graph = ToUndirected()(graph)


def is_patent_to_patent_edge(edge_type):
    """检查边是否为patent-to-patent边（edge_type=0）"""
    return edge_type == 0


def filter_patent_edges(data):
    """过滤出patent-to-patent边"""
    mask = is_patent_to_patent_edge(data.edge_type[data.edge_label_index[0]])
    return {
        'edge_label_index': data.edge_label_index[:, mask],
        'edge_label': data.edge_label[mask]
    }


class TimeDecayAttention(nn.Module):
    def __init__(self, time_dim=12, min_decay=0.1):
        super(TimeDecayAttention, self).__init__()
        self.time_dim = time_dim
        self.min_decay = min_decay

        # 可学习的月份衰减参数（从近到远衰减）
        self.month_decay = nn.Parameter(torch.linspace(1.0, min_decay, time_dim))

        # 频率增强层
        self.freq_enhance = nn.Sequential(
            nn.Linear(time_dim, 32),
            nn.ReLU(),
            nn.Linear(32, time_dim),
            nn.Sigmoid()
        )

        # 注意力计算层
        self.attention = nn.Sequential(
            nn.Linear(time_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, time_features):
        """
        Args:
            time_features: [num_edges, 12] 每个月的交易频率
        Returns:
            attention_weights: [num_edges, 1] 注意力权重
        """
        # 1. 应用频率增强（交易频率越高权重越大）
        freq_weights = self.freq_enhance(time_features)  # [num_edges, 12]

        # 2. 应用时间衰减（越近的月份权重越大）
        time_decay = self.month_decay.unsqueeze(0)  # [1, 12]
        decayed_features = time_features * freq_weights * time_decay  # [num_edges, 12]

        # 3. 计算综合注意力权重
        attention_weights = self.attention(decayed_features)  # [num_edges, 1]

        return attention_weights


class RGCN_LP(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_relations, time_dim=12):
        super(RGCN_LP, self).__init__()
        self.conv1 = RGCNConv(in_channels, hidden_channels, num_relations=num_relations, num_bases=4)
        self.conv2 = RGCNConv(hidden_channels, out_channels, num_relations=num_relations, num_bases=4)
        self.time_attention = TimeDecayAttention(time_dim)

    def encode(self, data: Data):
        x = data.x
        edge_index = data.edge_index
        edge_type = data.edge_type

        # 获取时间特征 (假设存储在data.time_attr中)
        time_features = data.time_attr if hasattr(data, 'time_attr') else torch.zeros(edge_index.size(1), 12).to(device)

        # 计算时间衰减注意力权重
        time_weights = self.time_attention(time_features)  # [num_edges, 1]

        # 第一层RGCN
        x = self.conv1(x, edge_index, edge_type)

        # 应用时间注意力权重
        x = x * time_weights if x.size(0) == time_weights.size(0) else x

        x = F.relu(x)

        # 第二层RGCN
        x = self.conv2(x, edge_index, edge_type)

        return x

    def decode(self, z, edge_label_index):
        src = z[edge_label_index[0]]
        dst = z[edge_label_index[1]]
        r = (src * dst).sum(dim=-1)
        return r

    def forward(self, data: Data, edge_label_index):
        z = self.encode(data)
        return self.decode(z, edge_label_index)


@torch.no_grad()
def test(model, val_data, test_data, optimal_threshold=None):
    model.eval()
    criterion = torch.nn.BCEWithLogitsLoss().to(device)

    # 只评估patent-to-patent边
    val_filtered = filter_patent_edges(val_data)
    out_val = model(val_data, val_filtered['edge_label_index']).sigmoid()
    y_pred_prob_val = out_val.cpu().numpy()
    y_true_val = val_filtered['edge_label'].cpu().numpy()

    if optimal_threshold is None:
        fpr, tpr, thresholds_roc = roc_curve(y_true_val, y_pred_prob_val)
        optimal_idx_roc = np.argmax(tpr - fpr)
        optimal_threshold_roc = thresholds_roc[optimal_idx_roc]
    else:
        optimal_threshold_roc = optimal_threshold

    # 只评估patent-to-patent边
    test_filtered = filter_patent_edges(test_data)
    out_test = model(test_data, test_filtered['edge_label_index']).sigmoid()
    y_pred_prob_test = out_test.cpu().numpy()
    y_true_test = test_filtered['edge_label'].cpu().numpy()
    edge_index_test = test_filtered['edge_label_index'].cpu().numpy()

    model.train()

    return (edge_index_test, y_pred_prob_test, y_true_test), optimal_threshold_roc


def save_prediction_results(edge_index, probabilities, labels, save_path):
    """保存预测结果到CSV文件"""
    df = pd.DataFrame({
        'source_patent': edge_index[0],
        'target_patent': edge_index[1],
        'predicted_prob': probabilities,
        'true_label': labels
    })

    # 按预测概率降序排序
    df = df.sort_values(by='predicted_prob', ascending=False)

    # 保存到CSV文件
    df.to_csv(save_path, index=False)
    print(f"预测结果已保存到: {save_path}")


def train_and_evaluate():
    global seed
    set_seed(seed)

    transform = RandomLinkSplit(
        num_val=0.1,
        num_test=0.1,
        is_undirected=True,
        add_negative_train_samples=True,
        neg_sampling_ratio=1,
    )
    train_data, val_data, test_data = transform(graph)
    train_data, val_data, test_data = train_data.to(device), val_data.to(device), test_data.to(device)

    save_model_path = root_path + '/models/rgcn.pkl'
    save_results_path = os.path.join(root_path, 'data', 'USPTO', 'link_prediction_results.csv')

    num_relations = int(graph.edge_type.max()) + 1  # 关系类型数量
    model = RGCN_LP(graph.num_features, 64, 128, num_relations).to(device)
    optimizer = torch.optim.Adam(params=model.parameters(), lr=0.005)
    criterion = torch.nn.BCEWithLogitsLoss().to(device)
    early_stopping = EarlyStopping(patience=50, verbose=True)
    min_epochs = 10
    best_model = None
    optimal_threshold_roc = 0
    model.train()

    for epoch in tqdm(range(50)):
        optimizer.zero_grad()
        # 只训练patent-to-patent边
        train_filtered = filter_patent_edges(train_data)
        edge_label_index = train_filtered['edge_label_index']
        edge_label = train_filtered['edge_label']

        out = model(train_data, edge_label_index).view(-1)
        loss = criterion(out, edge_label.float())
        loss.backward()
        optimizer.step()

        test_results, optimal_threshold = test(model, val_data, test_data)

        if epoch + 1 >= min_epochs:
            if loss.item() < early_stopping.val_loss_min or epoch == min_epochs - 1:
                best_model = copy.deepcopy(model)
                state = {'model': best_model.state_dict()}
                torch.save(state, save_model_path)
                optimal_threshold_roc = optimal_threshold
                final_test_results = test_results  # 保存最佳模型对应的测试结果

        early_stopping(loss, model)
        if early_stopping.early_stop:
            print("Early stopping")
            break

    if best_model is None:
        best_model = copy.deepcopy(model)

    final_test_results, _ = test(best_model, val_data, test_data, optimal_threshold_roc)

    # 保存预测结果
    edge_index, probs, labels = final_test_results
    save_prediction_results(edge_index, probs, labels, save_results_path)

    return final_test_results


def main():
    num_runs = 1
    all_results = []

    for run in range(num_runs):
        print(f"Run {run + 1}/{num_runs}")
        final_test_results = train_and_evaluate()
        all_results.append(final_test_results)

    # 输出测试集推荐结果
    edge_index, probs, labels = all_results[0]
    print("\n测试集推荐结果:")
    print(f"总推荐数: {len(probs)}")
    print(f"正样本数: {sum(labels)}")
    print(f"负样本数: {len(labels) - sum(labels)}")
    print(f"前10个最高概率的推荐:")
    sorted_indices = np.argsort(-probs)
    for i in range(10):
        idx = sorted_indices[i]
        print(f"专利对 {edge_index[0][idx]}-{edge_index[1][idx]}: 预测概率={probs[idx]:.4f}, 真实标签={labels[idx]}")


if __name__ == '__main__':
    main()