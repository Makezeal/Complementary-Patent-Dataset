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
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, f1_score, roc_curve
from pytorchtools import EarlyStopping
import copy

# 固定随机种子
seed = 1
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
data = torch.load(os.path.join(processed_dir, 'hetero_data_SBERT.pt'))

print('edge_types',data.edge_types)

print(data)
# 转换为同构图
graph = data.to_homogeneous().to(device)
print(graph)

# 设置为无向图
graph = ToUndirected()(graph)

def remove_edges(graph, ratio=0.1):
    edge_index = graph.edge_index
    num_edges = edge_index.size(1)
    num_to_remove = int(num_edges * ratio)

    indices_to_remove = set(random.sample(range(num_edges), num_to_remove))
    keep_mask = ~torch.tensor([i in indices_to_remove for i in range(num_edges)])
    new_edge_index = edge_index[:, keep_mask]

    graph.edge_index = new_edge_index
    return graph


class RGCN_LP(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_relations):
        super(RGCN_LP, self).__init__()
        self.conv1 = RGCNConv(in_channels, hidden_channels, num_relations=num_relations, num_bases=4)
        self.conv2 = RGCNConv(hidden_channels, out_channels, num_relations=num_relations, num_bases=4)

    def encode(self, data: Data):
        x = data.x
        edge_index = data.edge_index
        edge_type = data.edge_type
        x = F.relu(self.conv1(x, edge_index, edge_type))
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

    out_val = model(val_data, val_data.edge_label_index).sigmoid()
    y_pred_prob_val = out_val.cpu().numpy()
    y_true_val = val_data.edge_label.cpu().numpy()

    if optimal_threshold is None:
        fpr, tpr, thresholds_roc = roc_curve(y_true_val, y_pred_prob_val)
        optimal_idx_roc = np.argmax(tpr - fpr)
        optimal_threshold_roc = thresholds_roc[optimal_idx_roc]
    else:
        optimal_threshold_roc = optimal_threshold

    y_pred_val = (y_pred_prob_val > optimal_threshold_roc).astype(int)
    auc_val = roc_auc_score(y_true_val, y_pred_prob_val)
    acc_val = accuracy_score(y_true_val, y_pred_val)
    prec_val = precision_score(y_true_val, y_pred_val)
    rec_val = recall_score(y_true_val, y_pred_val)
    f1_val = f1_score(y_true_val, y_pred_val)
    ap_val = average_precision_score(y_true_val, y_pred_prob_val)

    out_test = model(test_data, test_data.edge_label_index).sigmoid()
    y_pred_prob_test = out_test.cpu().numpy()
    y_true_test = test_data.edge_label.cpu().numpy()

    y_pred_test = (y_pred_prob_test > optimal_threshold_roc).astype(int)
    auc_test = roc_auc_score(y_true_test, y_pred_prob_test)
    acc_test = accuracy_score(y_true_test, y_pred_test)
    prec_test = precision_score(y_true_test, y_pred_test)
    rec_test = recall_score(y_true_test, y_pred_test)
    f1_test = f1_score(y_true_test, y_pred_test)
    ap_test = average_precision_score(y_true_test, y_pred_prob_test)

    model.train()

    return (auc_val, acc_val, prec_val, rec_val, f1_val, ap_val), \
           (auc_test, acc_test, prec_test, rec_test, f1_test, ap_test), \
           optimal_threshold_roc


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

    num_relations = int(graph.edge_type.max()) + 1  # 关系类型数量
    model = RGCN_LP(graph.num_features, 64, 128, num_relations).to(device)
    optimizer = torch.optim.Adam(params=model.parameters(), lr=0.001)
    criterion = torch.nn.BCEWithLogitsLoss().to(device)
    early_stopping = EarlyStopping(patience=50, verbose=True)
    min_epochs = 10
    best_val_loss = float('inf')
    best_model = None
    optimal_threshold_roc = 0
    model.train()

    for epoch in tqdm(range(50)):
        optimizer.zero_grad()
        edge_label_index = train_data.edge_label_index
        edge_label = train_data.edge_label
        out = model(train_data, edge_label_index).view(-1)
        loss = criterion(out, edge_label.float())
        loss.backward()
        optimizer.step()

        val_metrics, test_metrics, optimal_threshold = test(model, val_data, test_data)

        print(
            'epoch {:03d} train_loss {:.8f} val_optimal_threshold {:.4f} test_auc {:.4f} test_acc {:.4f} test_prec {:.4f} test_rec {:.4f} test_f1 {:.4f} test_ap {:.4f}'.format(
                epoch, loss.item(), optimal_threshold, *test_metrics))

        if epoch + 1 >= min_epochs:
            if val_metrics[0] > best_val_loss or epoch == min_epochs - 1:
                best_val_loss = val_metrics[0]
                best_model = copy.deepcopy(model)
                state = {'model': best_model.state_dict()}
                torch.save(state, save_model_path)
                optimal_threshold_roc = optimal_threshold

    if best_model is None:
        best_model = copy.deepcopy(model)

    final_val_metrics, final_test_metrics, _ = test(best_model, val_data, test_data, optimal_threshold_roc)
    return final_val_metrics, final_test_metrics, optimal_threshold_roc


def main():
    num_runs = 1
    all_results = []

    for run in range(num_runs):
        print(f"Run {run + 1}/{num_runs}")
        final_val_metrics, final_test_metrics, optimal_threshold_roc = train_and_evaluate()
        print('final best auc:', final_test_metrics[0])
        print('final best acc:', final_test_metrics[1])
        print('final best prec:', final_test_metrics[2])
        print('final best rec:', final_test_metrics[3])
        print('final best f1:', final_test_metrics[4])
        print('final best ap:', final_test_metrics[5])
        print('optimal ROC threshold:', optimal_threshold_roc)
        all_results.append((*final_val_metrics, *final_test_metrics, optimal_threshold_roc))

    avg_metrics = np.mean([(r[6], r[7], r[8], r[9], r[10], r[11]) for r in all_results], axis=0)
    avg_optimal_threshold = np.mean([r[-1] for r in all_results])
    print(f'Average metrics (AUC, ACC, Prec, Rec, F1, AP): {avg_metrics}')
    print(f'Average optimal ROC threshold: {avg_optimal_threshold}')


if __name__ == '__main__':
    main()