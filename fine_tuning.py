import os
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import lightgbm as lgb
import pickle
import warnings

warnings.filterwarnings('ignore')

from IDCL import (
    SupConEncoderWithDynamic,
    CombinedFeatureDataset,
    collate_dynamic_batch,
    STATIC_DIM,
    DYNAMIC_DIM,
    COMBINED_DIM,
    DEVICE
)
from SGM import GAT_PATH, CSV_PATH

MODEL_PATH = "./model_checkpoints/contrastive.pth"
LGB_PATH = "./model_checkpoints/lightgbm.pkl"
FEATURE_CACHE = "./model_checkpoints/features.pt"
K = 4


class FeatureExtractor:
    def __init__(self):
        self.model = SupConEncoderWithDynamic(
            static_dim=STATIC_DIM,
            dynamic_dim=DYNAMIC_DIM,
            embed_dim=128
        ).to(DEVICE)

        if os.path.exists(MODEL_PATH):
            self.model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def extract_features(self, static_feat, dynamic_graphs):
        with torch.no_grad():
            static_feat = static_feat.unsqueeze(0).to(DEVICE)
            dynamic_graphs = [dynamic_graphs]

            batch_size = static_feat.shape[0]
            dynamic_features = []
            for i in range(batch_size):
                dyn_feat = self.model.dynamic_encoder(dynamic_graphs[i])
                dynamic_features.append(dyn_feat)
            dynamic_features = torch.cat(dynamic_features, dim=0)

            combined = torch.cat([static_feat, dynamic_features], dim=1)
            return combined.squeeze(0).cpu().numpy()

    def extract_from_dataset(self, dataset):
        features, labels = [], []
        for idx in tqdm(range(len(dataset)), desc="Extracting"):
            static_feat, dynamic_graphs, label = dataset[idx]
            feat = self.extract_features(static_feat, dynamic_graphs)
            if feat is not None:
                features.append(feat)
                labels.append(label)
        return np.array(features), np.array(labels)


def train_lgb(X_train, y_train, X_val, y_val):
    unique, counts = np.unique(y_train, return_counts=True)
    scale = counts[0] / counts[1] if len(unique) == 2 and counts[1] > 0 else 1.0

    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 3,
        'learning_rate': 0.01,
        'feature_fraction': 0.8,
        'verbose': -1,
        'random_state': 42,
        'scale_pos_weight': scale,
        'max_depth': 3,
    }

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    model = lgb.train(
        params,
        train_data,
        valid_sets=[train_data, val_data],
        num_boost_round=500,
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)]
    )
    return model


def evaluate(model, X, y, name="Test"):
    y_pred_prob = model.predict(X)
    y_pred = (y_pred_prob >= 0.5).astype(int)

    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, zero_division=0)
    rec = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)
    auc = roc_auc_score(y, y_pred_prob)
    cm = confusion_matrix(y, y_pred)

    print(f"\n{name}: Acc={acc:.4f} Prec={prec:.4f} Rec={rec:.4f} F1={f1:.4f} AUC={auc:.4f}")
    print(f"CM: TN={cm[0, 0]} FP={cm[0, 1]} FN={cm[1, 0]} TP={cm[1, 1]}")
    return {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'auc': auc}


def main():
    print("Loading dataset...")
    dataset = CombinedFeatureDataset("extracted_features.pt", CSV_PATH, k=K)

    if len(dataset) == 0:
        raise ValueError("Empty dataset")

    unique, counts = torch.unique(dataset.labels, return_counts=True)
    print(f"Labels: {dict(zip(unique.tolist(), counts.tolist()))}")

    indices = np.arange(len(dataset))
    train_idx, temp_idx = train_test_split(indices, test_size=0.4, random_state=42, stratify=dataset.labels.numpy())
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42,
                                         stratify=dataset.labels[temp_idx].numpy())

    print(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    if os.path.exists(FEATURE_CACHE):
        cache = torch.load(FEATURE_CACHE)
        features, labels = cache['features'], cache['labels']
        print(f"Loaded cached features: {len(features)}")
    else:
        extractor = FeatureExtractor()
        features, labels = extractor.extract_from_dataset(dataset)
        torch.save({'features': features, 'labels': labels}, FEATURE_CACHE)
        print(f"Extracted: {len(features)}")

    X_train, y_train = features[train_idx], labels[train_idx]
    X_val, y_val = features[val_idx], labels[val_idx]
    X_test, y_test = features[test_idx], labels[test_idx]

    print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}, Test shape: {X_test.shape}")

    model = train_lgb(X_train, y_train, X_val, y_val)

    evaluate(model, X_train, y_train, "Train")
    evaluate(model, X_val, y_val, "Val")
    evaluate(model, X_test, y_test, "Test")

    os.makedirs(os.path.dirname(LGB_PATH), exist_ok=True)
    with open(LGB_PATH, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {LGB_PATH}")


if __name__ == "__main__":
    main()