import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import remove_self_loops
from tqdm import tqdm
from typing import List, Tuple, Dict, Optional
import ruptures as rpt
from sklearn.preprocessing import StandardScaler
import math

from SGM import (
    CSVLoader, GATEncoder, compute_features, standardize_columns, clean_numeric,
    build_subgraph, rank_fusion, GAT_PATH
)


def pelt_slicing(transactions: pd.DataFrame, pen: float = 10) -> List[Tuple[int, int]]:
    if len(transactions) < 3:
        return [(0, len(transactions))]

    df = transactions.sort_values("timestamp").reset_index(drop=True)
    n = len(df)

    values = df["value"].values.astype(np.float64)
    ts = df["timestamp"].values

    gaps = np.zeros(n)
    for i in range(1, n):
        gaps[i] = (ts[i] - ts[i - 1]) / 3600

    features = np.column_stack([values, gaps])
    features = np.nan_to_num(features, nan=0.0)
    features = np.clip(features, -1e4, 1e4)

    scaler = StandardScaler()
    features = scaler.fit_transform(features)

    try:
        algo = rpt.Pelt(model="rbf").fit(features)
        cps = algo.predict(pen=pen)

        result = []
        start = 0
        for cp in cps:
            if cp > start:
                result.append((start, cp))
                start = cp
        result.append((start, n))
    except:
        result = [(0, n)]

    return result

class GRUCellDynamic(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, bias: bool = True):
        super(GRUCellDynamic, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bias = bias

        self.x2h = nn.Linear(input_size, 3 * hidden_size, bias=bias)
        self.h2h = nn.Linear(hidden_size, 3 * hidden_size, bias=bias)
        self.reset_parameters()

    def reset_parameters(self):
        std = 1.0 / math.sqrt(self.hidden_size)
        for w in self.parameters():
            w.data.uniform_(-std, std)

    def forward(self, x, hidden):
        gate_x = self.x2h(x)
        gate_h = self.h2h(hidden)

        i_r, i_i, i_n = gate_x.chunk(3, dim=1)
        h_r, h_i, h_n = gate_h.chunk(3, dim=1)

        resetgate = torch.sigmoid(i_r + h_r)
        inputgate = torch.sigmoid(i_i + h_i)
        newgate = torch.tanh(i_n + resetgate * h_n)

        hy = newgate + inputgate * (hidden - newgate)
        return hy


class DynamicGraphEncoder(nn.Module):
    def __init__(self, gat_encoder: GATEncoder, gat_out_dim: int = 32, gru_hidden_dim: int = 64):
        super(DynamicGraphEncoder, self).__init__()

        self.gat_encoder = gat_encoder
        self.gat_out_dim = gat_out_dim

        for param in self.gat_encoder.parameters():
            param.requires_grad = False

        self.gru_cell = GRUCellDynamic(
            input_size=gat_out_dim,
            hidden_size=gru_hidden_dim,
            bias=True
        )
        self.gru_hidden_dim = gru_hidden_dim

    def forward(self, time_slice_features: List[torch.Tensor]) -> torch.Tensor:
        if len(time_slice_features) == 0:
            return torch.zeros(1, self.gru_hidden_dim)

        batch_size = time_slice_features[0].shape[0]
        device = time_slice_features[0].device

        h_t = torch.zeros(batch_size, self.gru_hidden_dim, device=device)

        for feat_t in time_slice_features:
            h_t = self.gru_cell(feat_t, h_t)

        return h_t

    def extract_time_slice_graph_features(self, subgraph: Data) -> torch.Tensor:
        with torch.no_grad():
            node_embeddings = self.gat_encoder(subgraph.x, subgraph.edge_index)
            graph_feature = node_embeddings[0:1, :]
        return graph_feature


def build_time_slice_subgraph(
        center: str,
        nodes: List[str],
        id_map: Dict[str, int],
        time_slice_txs: List[pd.DataFrame]
) -> Optional[Data]:
    if len(time_slice_txs) == 0:
        return None

    df = pd.concat(time_slice_txs, ignore_index=True)
    df = standardize_columns(df)
    df = clean_numeric(df)

    edge_set = set()

    df_sub = df[
        (df["from"].isin(nodes)) &
        (df["to"].isin(nodes))
    ]

    for _, row in df_sub.iterrows():
        u = id_map.get(row["from"])
        v = id_map.get(row["to"])
        if u is not None and v is not None and u != v:
            edge_set.add((u, v))

    if len(edge_set) == 0:
        edge_index = torch.tensor([[], []], dtype=torch.long)
    else:
        edge_index = torch.tensor(list(edge_set), dtype=torch.long).t().contiguous()

    x = torch.zeros(len(nodes), 32)

    for node in nodes:
        node_idx = id_map[node]
        node_txs = df[(df["from"] == node) | (df["to"] == node)]

        if len(node_txs) > 0:
            x[node_idx] = compute_features(node_txs, node)

    return Data(x=x, edge_index=edge_index)


def extract_dynamic_features_for_center(
        center: str,
        csv_loader: CSVLoader,
        gat_encoder: GATEncoder,
        k: int = 4
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    result = build_subgraph(center, csv_loader, k=k)
    if result is None:
        return None

    static_graph, label, static_feature = result

    df = csv_loader.get_center_tx(center)
    if df is None or len(df) == 0:
        return None

    df = standardize_columns(df)
    df = clean_numeric(df)

    direct = df[df["direct"].astype(str).str.upper() == "TRUE"]
    if len(direct) == 0:
        return None

    pairs = []
    for (f, t), g in direct.groupby(["from", "to"]):
        neighbor = t if f == center else f
        pairs.append({"neighbor": neighbor, "avg_value": g["value"].mean()})

    rank_df = pd.DataFrame(pairs)
    if len(rank_df) == 0:
        return None

    top_neighbors = rank_fusion(rank_df, k=k)["neighbor"].tolist()
    nodes = [center] + top_neighbors
    id_map = {n: i for i, n in enumerate(nodes)}

    all_txs = csv_loader.get_center_tx(center)
    if all_txs is None:
        return None

    all_txs_df = all_txs.sort_values("timestamp").reset_index(drop=True)

    slices = pelt_slicing(all_txs_df, pen=10)

    time_slice_graph_features = []
    dynamic_encoder = DynamicGraphEncoder(gat_encoder)

    for start_idx, end_idx in slices:
        slice_txs = [all_txs_df.iloc[start_idx:end_idx].copy()]

        slice_graph = build_time_slice_subgraph(
            center=center,
            nodes=nodes,
            id_map=id_map,
            time_slice_txs=slice_txs
        )

        if slice_graph is None:
            x = torch.zeros(len(nodes), 32)
            if len(slice_txs) > 0:
                df_slice = pd.concat(slice_txs)
                center_txs = df_slice[(df_slice["from"] == center) | (df_slice["to"] == center)]
                if len(center_txs) > 0:
                    x[0] = compute_features(center_txs, center)
            edge_index = torch.tensor([[], []], dtype=torch.long)
            slice_graph = Data(x=x, edge_index=edge_index)

        if slice_graph.edge_index.size(1) == 0:
            with torch.no_grad():
                zero_feat = torch.zeros(1, dynamic_encoder.gat_out_dim)
            time_slice_graph_features.append(zero_feat)
        else:
            graph_feature = dynamic_encoder.extract_time_slice_graph_features(slice_graph)
            time_slice_graph_features.append(graph_feature)

    if len(time_slice_graph_features) == 0:
        zero_feat = torch.zeros(1, dynamic_encoder.gat_out_dim)
        time_slice_graph_features.append(zero_feat)

    dynamic_feature = dynamic_encoder(time_slice_graph_features)

    return dynamic_feature.squeeze(0), static_feature


def extract_dynamic_features(csv_path: str, k: int = 4) -> Tuple[List[torch.Tensor], List[int], List[str]]:
    csv_loader = CSVLoader(csv_path)
    gat_encoder = GATEncoder()
    if os.path.exists(GAT_PATH):
        gat_encoder.load_state_dict(torch.load(GAT_PATH, map_location="cpu"))
        print(f"Loaded GAT from {GAT_PATH}")
    else:
        raise FileNotFoundError(f"GAT model not found at {GAT_PATH}. Please run subgraph.py first.")

    gat_encoder.eval()
    for param in gat_encoder.parameters():
        param.requires_grad = False

    dynamic_features = []
    labels = []
    centers_out = []

    for center in tqdm(csv_loader.centers, desc="Extracting dynamic features"):
        label = None
        df = csv_loader.get_center_tx(center)
        if df is not None and "label" in df.columns:
            label = int(df["label"].iloc[0])

        if label is None:
            continue

        result = extract_dynamic_features_for_center(center, csv_loader, gat_encoder, k=k)

        if result is not None:
            dynamic_feat, static_feat = result
            dynamic_features.append(dynamic_feat)
            labels.append(label)
            centers_out.append(center)

    return dynamic_features, labels, centers_out


if __name__ == "__main__":
    from SGM import CSV_PATH
    dynamic_feats, labels, centers = extract_dynamic_features(CSV_PATH, k=4)
