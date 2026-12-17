import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from torch_geometric.utils import remove_self_loops
from tqdm import tqdm

MODEL_DIR = "./model_checkpoints"
os.makedirs(MODEL_DIR, exist_ok=True)
GAT_PATH = os.path.join(MODEL_DIR, "subgraph.pth")

CSV_PATH = r"./data.csv"


def standardize_columns(df):
    df.columns = [c.lower() for c in df.columns]
    rename_map = {
        "from": "from",
        "to": "to",
        "timestamp": "timestamp",
        "time": "timestamp"
    }
    df = df.rename(columns=rename_map)
    return df


def clean_numeric(df):
    return df


def rank_fusion(df, k=4):
    return df.head(k)


def compute_features(tx, node):
    return torch.randn(32)


class CSVLoader:
    def __init__(self, csv_path):
        print(f"Loading CSV: {csv_path}")
        self.df = pd.read_csv(csv_path, low_memory=False)
        self.df = standardize_columns(self.df)
        self.df = clean_numeric(self.df)

        required_cols = {"from", "to", "timestamp", "value", "center_address", "label"}
        if not required_cols.issubset(self.df.columns):
            raise ValueError(f"CSV缺少必要列。需要: {required_cols}")

        if "direct" not in self.df.columns:
            self.df["direct"] = True

        self.centers = self.df["center_address"].unique().tolist()
        print(f"Loaded {len(self.df)} transactions, {len(self.centers)} centers")

    def get_center_tx(self, center):
        df = self.df[self.df["center_address"] == center]
        if len(df) == 0:
            return None
        return df


class GATEncoder(nn.Module):
    def __init__(self, in_dim=32, hidden=64, out_dim=32):
        super().__init__()
        self.gat1 = GATConv(in_dim, hidden, heads=4, concat=True, dropout=0.1)
        self.gat2 = GATConv(hidden * 4, hidden, heads=4, concat=True, dropout=0.1)
        self.gat3 = GATConv(hidden * 4, out_dim, heads=1, concat=False, dropout=0.1)
        self.reset_parameters()

    def reset_parameters(self):
        for module in [self.gat1, self.gat2, self.gat3]:
            module.reset_parameters()

    def forward(self, x, edge_index):
        x = torch.nan_to_num(x, nan=0.0)
        edge_index, _ = remove_self_loops(edge_index)
        x = F.elu(self.gat1(x, edge_index))
        x = F.elu(self.gat2(x, edge_index))
        x = self.gat3(x, edge_index)
        return x


class Decoder(nn.Module):
    def __init__(self, emb_dim=32, out_dim=32):
        super().__init__()
        self.lin1 = nn.Linear(emb_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.lin2 = nn.Linear(64, out_dim)

    def forward(self, z):
        z = self.bn1(F.relu(self.lin1(z)))
        return self.lin2(z)


def build_subgraph(center, csv_loader, k=4):
    df = csv_loader.get_center_tx(center)
    if df is None or len(df) == 0:
        return None

    direct = df[df["direct"].astype(str).str.upper() == "TRUE"]
    if len(direct) == 0:
        return None

    pairs = []
    for (f, t), g in direct.groupby(["from", "to"]):
        neighbor = t if f == center else f
        pairs.append({
            "neighbor": neighbor,
            "avg_value": g["value"].mean()
        })

    rank_df = pd.DataFrame(pairs)
    if len(rank_df) == 0:
        return None

    top_neighbors = rank_fusion(rank_df, k=k)["neighbor"].tolist()
    nodes = [center] + top_neighbors
    id_map = {n: i for i, n in enumerate(nodes)}

    edge_set = set()
    df_sub = df[(df["from"].isin(nodes)) & (df["to"].isin(nodes))]

    for _, row in df_sub.iterrows():
        u = id_map[row["from"]]
        v = id_map[row["to"]]
        if u != v:
            edge_set.add((u, v))

    if len(edge_set) == 0:
        return None

    edge_index = torch.tensor(list(edge_set), dtype=torch.long).t().contiguous()

    x = torch.zeros(len(nodes), 32)
    for node in nodes:
        node_tx = df[(df["from"] == node) | (df["to"] == node)]
        x[id_map[node]] = compute_features(node_tx, node)

    label = int(df["label"].iloc[0])

    return Data(x=x, edge_index=edge_index), label, x[0]


def train_gat(graphs):
    encoder = GATEncoder()
    decoder = Decoder()

    opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=0.001, weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', patience=5)

    best_loss = float('inf')
    patience_counter = 0
    max_patience = 10

    for epoch in range(50):
        encoder.train()
        decoder.train()
        total_loss = 0
        valid_batches = 0

        for g in graphs:
            if g is None or torch.isnan(g.x).any() or g.edge_index.size(1) == 0:
                continue

            x = g.x.clone()
            mask = torch.rand_like(x) < 0.15
            if mask.sum() == 0:
                continue

            x_masked = x.clone()
            x_masked[mask] = 0.0

            z = encoder(x_masked, g.edge_index)
            recon = decoder(z)

            recon_masked = recon[mask]
            target_masked = x[mask]

            if torch.isnan(recon_masked).any() or torch.isnan(target_masked).any():
                continue

            loss = F.mse_loss(recon_masked, target_masked)

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(decoder.parameters()), 1.0
            )
            opt.step()

            total_loss += loss.item()
            valid_batches += 1

        if valid_batches > 0:
            avg_loss = total_loss / valid_batches
            print(f"Epoch {epoch:2d} | Loss {avg_loss:.6f} | Batches {valid_batches}")
            scheduler.step(avg_loss)

            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                torch.save(encoder.state_dict(), GAT_PATH)
            else:
                patience_counter += 1
                if patience_counter >= max_patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

    encoder.load_state_dict(torch.load(GAT_PATH))
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    return encoder


def extract_interaction_features(csv_path, k=4):
    csv_loader = CSVLoader(csv_path)

    graphs = []
    raw_features = {}
    labels = {}
    centers = []

    for center in tqdm(csv_loader.centers, desc="Building subgraphs"):
        result = build_subgraph(center, csv_loader, k=k)

        if result is None:
            continue

        g, label, feat = result

        if g is None or torch.isnan(g.x).any():
            continue
        if g.edge_index is None or g.edge_index.size(1) == 0:
            continue

        graphs.append(g)
        raw_features[center] = feat
        labels[center] = label
        centers.append(center)

    if len(graphs) == 0:
        raise ValueError("No valid graphs constructed!")

    print(f"Built {len(graphs)} subgraphs")

    all_x = torch.cat([g.x for g in graphs], dim=0)
    mean = all_x.mean(dim=0)
    std = all_x.std(dim=0)
    std[std < 1e-8] = 1.0

    for g in graphs:
        g.x = (g.x - mean) / std
        g.x = torch.nan_to_num(g.x, nan=0.0, posinf=0.0, neginf=0.0)

    if os.path.exists(GAT_PATH):
        encoder = GATEncoder()
        encoder.load_state_dict(torch.load(GAT_PATH, map_location="cpu"))
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad = False
        print("Loaded pre-trained GAT")
    else:
        print("Training GAT...")
        encoder = train_gat(graphs)

    features = []
    label_list = []

    with torch.no_grad():
        for center, g in zip(centers, graphs):
            z = encoder(g.x, g.edge_index)[0]
            interaction = torch.cat([raw_features[center], z])

            if torch.isnan(interaction).any():
                continue

            features.append(interaction)
            label_list.append(labels[center])

    features = torch.stack(features)

    mean = features.mean(dim=0)
    std = features.std(dim=0)
    std[std < 1e-8] = 1.0

    features = (features - mean) / std
    features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    labels = torch.tensor(label_list)

    print(f"Final samples: {features.shape[0]}")

    return features, labels, centers


if __name__ == "__main__":
    feats, labs, centers = extract_interaction_features(CSV_PATH, k=4)

    torch.save({
        "features": feats,
        "labels": labs,
        "centers": centers
    }, "extracted_features.pt")

    print("Feature extraction completed.")