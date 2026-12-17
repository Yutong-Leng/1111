import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

from DTSC import (
    build_time_slice_subgraph,
    pelt_slicing,
    GRUCellDynamic,
    DynamicGraphEncoder
)
from SGM import (
    CSVLoader, GATEncoder, GAT_PATH, build_subgraph,
    compute_features, standardize_columns, clean_numeric
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "./model_checkpoints/contrastive.pth"
BATCH_SIZE = 256
EPOCHS = 100
TEMP = 0.05
EMBED_DIM = 128
STATIC_DIM = 32
DYNAMIC_DIM = 64
COMBINED_DIM = STATIC_DIM + DYNAMIC_DIM


def balance_data(X, Y):
    from sklearn.metrics.pairwise import euclidean_distances

    X = X.numpy() if torch.is_tensor(X) else X
    Y = Y.numpy() if torch.is_tensor(Y) else Y

    unique, counts = np.unique(Y, return_counts=True)
    X_aug = X.copy()
    Y_aug = Y.copy()

    max_count = max(counts)
    for cls in unique:
        if counts[np.where(unique == cls)[0][0]] < max_count:
            idx = np.where(Y == cls)[0]
            n_generate = max_count - len(idx)
            for _ in range(n_generate):
                if len(idx) >= 2:
                    i, j = np.random.choice(idx, 2, replace=False)
                    alpha = np.random.uniform(0, 1)
                    new_sample = X[i] + alpha * (X[j] - X[i])
                    X_aug = np.vstack([X_aug, new_sample])
                    Y_aug = np.append(Y_aug, cls)

    to_remove = set()
    for cls in unique:
        cls_idx = np.where(Y_aug == cls)[0]
        other_idx = np.where(Y_aug != cls)[0]

        if len(cls_idx) > 0 and len(other_idx) > 0:
            sample_size = min(100, len(cls_idx))
            check_idx = np.random.choice(cls_idx, sample_size, replace=False)

            for i in check_idx:
                dist = euclidean_distances([X_aug[i]], X_aug[other_idx])
                if dist.min() < 0.01:
                    to_remove.add(i)

    keep = [i for i in range(len(X_aug)) if i not in to_remove]
    X_final = X_aug[keep]
    Y_final = Y_aug[keep]
    return torch.tensor(X_final, dtype=torch.float32), torch.tensor(Y_final, dtype=torch.long)


class GRUCellDynamic(nn.Module):
    def __init__(self, input_size, hidden_size, bias=True):
        super(GRUCellDynamic, self).__init__()
        self.x2h = nn.Linear(input_size, 3 * hidden_size, bias=bias)
        self.h2h = nn.Linear(hidden_size, 3 * hidden_size, bias=bias)

    def forward(self, x, hidden):
        gate_x = self.x2h(x)
        gate_h = self.h2h(hidden)
        i_r, i_i, i_n = gate_x.chunk(3, dim=1)
        h_r, h_i, h_n = gate_h.chunk(3, dim=1)
        resetgate = torch.sigmoid(i_r + h_r)
        inputgate = torch.sigmoid(i_i + h_i)
        newgate = torch.tanh(i_n + resetgate * h_n)
        return newgate + inputgate * (hidden - newgate)


class TrainableDynamicEncoder(nn.Module):
    def __init__(self, gat_in_dim=32, gat_hidden=64, gat_out_dim=32, gru_hidden_dim=64):
        super().__init__()
        self.gat_encoder = GATEncoder(in_dim=gat_in_dim, hidden=gat_hidden, out_dim=gat_out_dim)
        if os.path.exists(GAT_PATH):
            self.gat_encoder.load_state_dict(torch.load(GAT_PATH, map_location="cpu"))
        for param in self.gat_encoder.parameters():
            param.requires_grad = False
        self.gat_encoder.eval()
        self.gat_out_dim = gat_out_dim
        self.gru_cell = GRUCellDynamic(input_size=gat_out_dim, hidden_size=gru_hidden_dim)
        self.gru_hidden_dim = gru_hidden_dim

    def extract_time_slice_features(self, subgraph):
        with torch.no_grad():
            return self.gat_encoder(subgraph.x, subgraph.edge_index)[0:1, :]

    def forward(self, time_slice_graphs):
        device = next(self.gru_cell.parameters()).device
        h_t = torch.zeros(1, self.gru_hidden_dim, device=device)
        for graph in time_slice_graphs:
            if graph is None or graph.edge_index.size(1) == 0:
                feat_t = torch.zeros(1, self.gat_out_dim, device=device)
            else:
                feat_t = self.extract_time_slice_features(graph)
            h_t = self.gru_cell(feat_t, h_t)
        return h_t


class SupConEncoderWithDynamic(nn.Module):
    def __init__(self, static_dim=32, dynamic_dim=64, embed_dim=128):
        super().__init__()
        self.dynamic_encoder = TrainableDynamicEncoder(
            gat_in_dim=32, gat_hidden=64, gat_out_dim=32, gru_hidden_dim=dynamic_dim
        )
        self.net = nn.Sequential(
            nn.Linear(static_dim + dynamic_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, embed_dim)
        )

    def forward(self, static_feat, dynamic_graphs):
        batch_size = static_feat.shape[0]
        dynamic_features = []
        for i in range(batch_size):
            dyn_feat = self.dynamic_encoder(dynamic_graphs[i])
            dynamic_features.append(dyn_feat)
        dynamic_features = torch.cat(dynamic_features, dim=0)
        combined = torch.cat([static_feat, dynamic_features], dim=1)
        return F.normalize(self.net(combined), dim=1)


class CombinedFeatureDataset(Dataset):
    def __init__(self, static_pt_path, csv_path, k=4):
        static_data = torch.load(static_pt_path)
        self.static_features = torch.nan_to_num(static_data["features"], nan=0.0)
        self.labels = static_data["labels"]
        self.centers = static_data["centers"]

        self.csv_loader = CSVLoader(csv_path)
        self.k = k
        self.graphs_cache = self._build_graphs()

        if len(np.unique(self.labels.numpy())) > 1:
            self.static_features, self.labels = balance_data(self.static_features, self.labels)

    def _build_graphs(self):
        cache = {}
        gat_encoder = GATEncoder()
        if os.path.exists(GAT_PATH):
            gat_encoder.load_state_dict(torch.load(GAT_PATH, map_location="cpu"))
        gat_encoder.eval()

        for center in tqdm(self.centers, desc="Building graphs"):
            try:
                result = build_subgraph(center, self.csv_loader, k=self.k)
                if result is None:
                    x = torch.zeros(1, 32)
                    edge_index = torch.tensor([[], []], dtype=torch.long)
                    cache[center] = [Data(x=x, edge_index=edge_index)]
                    continue

                g, label, feat = result
                df = self.csv_loader.get_center_tx(center)
                if df is None:
                    x = torch.zeros(1, 32)
                    edge_index = torch.tensor([[], []], dtype=torch.long)
                    cache[center] = [Data(x=x, edge_index=edge_index)]
                    continue

                df = df.sort_values("timestamp").reset_index(drop=True)
                slices = pelt_slicing(df, pen=10)

                direct = df[df["direct"].astype(str).str.upper() == "TRUE"]
                pairs = []
                for (f, t), g2 in direct.groupby(["from", "to"]):
                    neighbor = t if f == center else f
                    pairs.append({"neighbor": neighbor, "avg_value": g2["value"].mean()})
                rank_df = pd.DataFrame(pairs)
                if len(rank_df) > 0:
                    top_neighbors = rank_df.sort_values("avg_value", ascending=False).head(self.k)["neighbor"].tolist()
                else:
                    top_neighbors = []
                nodes = [center] + top_neighbors
                id_map = {n: i for i, n in enumerate(nodes)}

                time_graphs = []
                for start, end in slices:
                    slice_txs = [df.iloc[start:end].copy()]
                    sg = build_time_slice_subgraph(center, nodes, id_map, slice_txs)
                    if sg is None:
                        x = torch.zeros(len(nodes), 32)
                        edge_index = torch.tensor([[], []], dtype=torch.long)
                        sg = Data(x=x, edge_index=edge_index)
                    time_graphs.append(sg)

                cache[center] = time_graphs if time_graphs else [
                    Data(x=torch.zeros(1, 32), edge_index=torch.tensor([[], []], dtype=torch.long))]
            except:
                x = torch.zeros(1, 32)
                edge_index = torch.tensor([[], []], dtype=torch.long)
                cache[center] = [Data(x=x, edge_index=edge_index)]
        return cache

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.static_features[idx], self.graphs_cache.get(self.centers[idx], []), self.labels[idx]


def collate_dynamic_batch(batch):
    static_features = torch.stack([b[0] for b in batch])
    dynamic_graphs_list = [b[1] for b in batch]
    labels = torch.tensor([b[2] for b in batch])
    return static_features, dynamic_graphs_list, labels


class DynamicBalancedBatchSampler(Sampler):
    def __init__(self, labels, batch_size):
        self.labels = labels.numpy() if torch.is_tensor(labels) else labels
        self.batch_size = batch_size
        self.classes = np.unique(self.labels)
        self.class_indices = {c: np.where(self.labels == c)[0] for c in self.classes}

    def __iter__(self):
        per_class = self.batch_size // len(self.classes)
        idxs = {c: np.random.permutation(v).tolist() for c, v in self.class_indices.items()}
        batches = []
        max_len = max(len(v) for v in idxs.values())
        for _ in range(max_len // per_class + 1):
            batch = []
            for c in self.classes:
                pool = idxs[c]
                if len(pool) >= per_class:
                    chosen = np.random.choice(pool, per_class, replace=False)
                else:
                    chosen = np.random.choice(pool, per_class, replace=True)
                batch.extend(chosen)
            np.random.shuffle(batch)
            batches.append(batch)
        return iter(batches)

    def __len__(self):
        return 10


class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        batch_size = features.shape[0]
        similarity = torch.matmul(features, features.T) / self.temperature
        mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float()
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=features.device)
        mask = mask * logits_mask
        exp_sim = torch.exp(similarity) * logits_mask
        log_prob = similarity - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)
        positives = mask.sum(dim=1)
        valid = positives > 0
        if valid.sum() == 0:
            return None
        mean_log_prob = (mask * log_prob).sum(dim=1) / (positives + 1e-12)
        return -mean_log_prob[valid].mean()


def train_supcon_combined(static_pt_path, csv_path, k=4):
    if os.path.exists(MODEL_PATH):
        model = SupConEncoderWithDynamic(static_dim=STATIC_DIM, dynamic_dim=DYNAMIC_DIM, embed_dim=EMBED_DIM).to(DEVICE)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        return model

    dataset = CombinedFeatureDataset(static_pt_path, csv_path, k=k)
    if len(dataset) == 0:
        raise ValueError("Empty dataset")

    train_idx, val_idx = train_test_split(np.arange(len(dataset)), test_size=0.3, random_state=42)
    train_set = torch.utils.data.Subset(dataset, train_idx)
    val_set = torch.utils.data.Subset(dataset, val_idx)

    train_labels = dataset.labels[train_idx]
    train_sampler = DynamicBalancedBatchSampler(train_labels, BATCH_SIZE)
    train_loader = DataLoader(train_set, batch_sampler=train_sampler, collate_fn=collate_dynamic_batch)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_dynamic_batch)

    model = SupConEncoderWithDynamic(static_dim=STATIC_DIM, dynamic_dim=DYNAMIC_DIM, embed_dim=EMBED_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = SupConLoss(TEMP)
    best_val = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        train_losses = []
        for static_feat, dynamic_graphs, y in train_loader:
            static_feat, y = static_feat.to(DEVICE), y.to(DEVICE)
            emb = model(static_feat, dynamic_graphs)
            loss = criterion(emb, y)
            if loss is None:
                continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for static_feat, dynamic_graphs, y in val_loader:
                static_feat, y = static_feat.to(DEVICE), y.to(DEVICE)
                emb = model(static_feat, dynamic_graphs)
                loss = criterion(emb, y)
                if loss is not None:
                    val_losses.append(loss.item())

        train_loss = np.mean(train_losses) if train_losses else float("nan")
        val_loss = np.mean(val_losses) if val_losses else float("nan")
        print(f"Epoch {epoch + 1}/{EPOCHS} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), MODEL_PATH)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    return model


if __name__ == "__main__":
    from SGM import CSV_PATH
    model = train_supcon_combined("extracted_features.pt", CSV_PATH, k=4)