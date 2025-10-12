# -*- coding:utf-8 -*-

import os
import sys
import matplotlib.pyplot as plt

from tqdm import tqdm

root_path = os.path.abspath(os.path.dirname(os.getcwd()))
sys.path.append(root_path)

import numpy as np
import random

from pytorchtools import EarlyStopping
from util import get_metrics

import copy

import torch
import torch_geometric.transforms as T
from torch import nn
from torch_geometric.datasets import DBLP
from torch_geometric.nn import HGTConv
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, \
    f1_score, roc_curve

# 固定随机种子
seed = 5
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Define the path to the processed files
processed_dir = os.path.join(root_path, 'data', 'USPTO', 'hetero_data')

# Load the processed data
data = torch.load(os.path.join(processed_dir, 'hetero_data_ESimCSE.pt'))
print('graph', data)

graph = data

# graph['ipc_class'].x = torch.randn((graph['ipc_class'].num_nodes, 128))
# graph['patentee'].x = torch.randn((graph['patentee'].num_nodes, 128))
# graph['cited_patent'].x = torch.randn((graph['cited_patent'].num_nodes, 128))
print('graph', graph)
graph = graph.to(device)

node_types, edge_types = graph.metadata()
homogeneous_graph = graph.to_homogeneous()
graph = T.ToUndirected()(graph)


# 随机移除一定比例的边
def remove_edges(graph, ratio=0.1):
    edge_index_dict = graph.edge_index_dict
    new_edge_index_dict = {}

    for key in edge_index_dict:
        edge_index = edge_index_dict[key]
        num_edges = edge_index.size(1)
        num_to_remove = int(num_edges * ratio)

        # 生成要移除的边的索引
        indices_to_remove = set(random.sample(range(num_edges), num_to_remove))

        # 移除这些边
        keep_mask = ~torch.tensor([i in indices_to_remove for i in range(num_edges)])
        new_edge_index = edge_index[:, keep_mask]

        new_edge_index_dict[key] = new_edge_index

    # 更新图的边索引字典
    graph.edge_index_dict = new_edge_index_dict
    return graph


# 使用之前
# graph = remove_edges(graph, ratio=0.2)  # 例如移除20%的边
print('随机移除边后的图', graph)

train_data, val_data, test_data = T.RandomLinkSplit(
    num_val=0.1,
    num_test=0.1,
    is_undirected=True,
    add_negative_train_samples=True,
    neg_sampling_ratio=1.0,  # 设置负采样比例为1:1
    edge_types=[('patent', 'to', 'patent')]
)(graph)

# 函数用于统计正负样本数量
def count_pos_neg_edges(data):
    pos_edges = (data['patent', 'to', 'patent'].edge_label == 1).sum().item()
    neg_edges = (data['patent', 'to', 'patent'].edge_label == 0).sum().item()
    return pos_edges, neg_edges

# 统计并打印每个数据集中的正负样本数量
for name, dataset in zip(['Train', 'Validation', 'Test'], [train_data, val_data, test_data]):
    pos_edges, neg_edges = count_pos_neg_edges(dataset)
    print(f"{name} set: Positive edges {pos_edges}, Negative edges {neg_edges}")


class HGT_LP(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(HGT_LP, self).__init__()
        self.conv1 = HGTConv(in_channels, hidden_channels, graph.metadata(), heads=4)
        self.conv2 = HGTConv(hidden_channels, out_channels, graph.metadata(), heads=4)

    def encode(self, data):
        x_dict, edge_index_dict = data.x_dict, data.edge_index_dict
        x = self.conv1(x_dict, edge_index_dict)
        x = self.conv2(x, edge_index_dict)
        return x

    def decode(self, z, edge_label_index):
        src = z['patent'][edge_label_index[0]]
        dst = z['patent'][edge_label_index[1]]
        r = (src * dst).sum(dim=-1)
        return r

    def forward(self, data, edge_label_index):
        z = self.encode(data)
        return self.decode(z, edge_label_index)


@torch.no_grad()
def test(model, data):
    model.eval()
    criterion = torch.nn.BCEWithLogitsLoss().to(device)

    # 计算损失和预测概率
    out = model(data, data['patent', 'to', 'patent'].edge_label_index).view(-1).sigmoid()
    y_pred_prob = out.cpu().numpy()
    y_true = data['patent', 'to', 'patent'].edge_label.cpu().numpy()

    # 计算ROC曲线
    fpr, tpr, thresholds_roc = roc_curve(y_true, y_pred_prob)

    # 找到最佳阈值点（根据验证集）
    optimal_idx_roc = np.argmax(tpr - fpr)
    optimal_threshold_roc = thresholds_roc[optimal_idx_roc]

    # 使用最佳阈值计算各项指标
    y_pred = (y_pred_prob > optimal_threshold_roc).astype(int)
    auc = roc_auc_score(y_true, y_pred_prob)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    ap = average_precision_score(y_true, y_pred_prob)

    loss = criterion(out.to(device), data['patent', 'to', 'patent'].edge_label.to(device)).item()
    model.train()

    return loss, auc, acc, prec, rec, f1, ap, fpr, tpr, optimal_threshold_roc


def train():
    save_model_path = root_path + '/models/hgt.pkl'
    model = HGT_LP(-1, 64, 128).to(device)
    optimizer = torch.optim.Adam(params=model.parameters(), lr=0.001)
    criterion = torch.nn.BCEWithLogitsLoss().to(device)
    min_epochs = 10
    min_val_loss = np.inf
    best_model = None
    final_test_auc = 0
    final_test_acc = 0
    final_test_prec = 0
    final_test_rec = 0
    final_test_f1 = 0
    final_test_ap = 0
    best_threshold = 0
    model.train()
    for epoch in tqdm(range(50)):
        optimizer.zero_grad()
        edge_label_index = train_data['patent', 'to', 'patent'].edge_label_index
        edge_label = train_data['patent', 'to', 'patent'].edge_label
        out = model(train_data, edge_label_index).view(-1)
        loss = criterion(out, edge_label)
        loss.backward()
        optimizer.step()

        # 验证并确定最佳阈值
        val_loss, val_auc, _, _, _, _, _, _, _, optimal_threshold_roc = test(model, val_data)

        # 测试并记录结果
        test_loss, test_auc, test_acc, test_prec, test_rec, test_f1, test_ap, _, _, _ = test(model, test_data)

        if epoch + 1 > min_epochs and val_loss < min_val_loss:
            min_val_loss = val_loss
            final_test_auc = test_auc
            final_test_acc = test_acc
            final_test_prec = test_prec
            final_test_rec = test_rec
            final_test_f1 = test_f1
            final_test_ap = test_ap
            best_model = copy.deepcopy(model)
            best_threshold = optimal_threshold_roc
            state = {'model': best_model.state_dict(), 'optimal_threshold': best_threshold}
            torch.save(state, save_model_path)

        print(
            'epoch {:03d} train_loss {:.8f} val_loss {:.4f} val_auc {:.4f} test_auc {:.4f} test_acc {:.4f} test_prec {:.4f} test_rec {:.4f} test_f1 {:.4f} test_ap {:.4f}'.format(
                epoch, loss.item(), val_loss, val_auc, test_auc, test_acc, test_prec, test_rec, test_f1, test_ap))

    return final_test_auc, final_test_acc, final_test_prec, final_test_rec, final_test_f1, final_test_ap, best_threshold


def plot_curves(fpr, tpr, optimal_threshold_roc, y_true, y_pred_prob):
    # 绘制ROC曲线
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label='ROC curve (area = %0.2f)' % roc_auc_score(y_true, y_pred_prob))
    plt.plot([0, 1], [0, 1], 'k--')
    plt.scatter(fpr[np.argmax(tpr - fpr)], tpr[np.argmax(tpr - fpr)], color='red', label='Optimal ROC Threshold')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend()
    plt.show()


def main():
    test_auc, test_acc, test_prec, test_rec, test_f1, test_ap, best_threshold = train()
    print('final best auc:', test_auc)
    print('final best acc:', test_acc)
    print('final best prec:', test_prec)
    print('final best rec:', test_rec)
    print('final best f1:', test_f1)
    print('final best ap:', test_ap)
    print('final best threshold:', best_threshold)


if __name__ == '__main__':
    main()