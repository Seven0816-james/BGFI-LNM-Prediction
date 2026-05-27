import os
import argparse
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import re
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from typing import Optional


def calculate_clinical_metrics(y_true, y_pred_prob):
    # 1. Calculate AUC and ROC curve
    auc = roc_auc_score(y_true, y_pred_prob)
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)

    # 2. Find the optimal threshold using the Youden index
    youden_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[youden_idx]

    # 3. Convert probabilities into binary labels using the optimal threshold
    y_pred_binary = (np.array(y_pred_prob) >= optimal_threshold).astype(int)

    # 4. Compute the confusion matrix
    cm = confusion_matrix(y_true, y_pred_binary, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # 5. Compute clinical metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1_score = (
        2 * (precision * sensitivity) / (precision + sensitivity)
        if (precision + sensitivity) > 0
        else 0.0
    )

    return {
        "AUC": auc,
        "Optimal_Threshold": optimal_threshold,
        "Accuracy": accuracy,
        "Sensitivity (Recall)": sensitivity,
        "Specificity": specificity,
        "Precision": precision,
        "F1-Score": f1_score,
    }

# ==========================================
# Import the ZoomMIL backbone
# ==========================================
from zoommil_dual import ZoomMIL

class ZoomMILWrapper(nn.Module):
    def __init__(self, in_feat_dim=512, hidden_dim=64):
        super(ZoomMILWrapper, self).__init__()
        self.model = ZoomMIL(in_feat_dim=in_feat_dim, n_cls=1, hidden_feat_dim=hidden_dim)
        self.model.classifier = nn.Identity()

    def forward(self, x_list, coords_list):
        # Receive aux_logits returned by ZoomMIL
        logits, Y_prob, Y_hat, A_high, aux_logits = self.model(x_list, coords_list)
        return logits, aux_logits

class ClinicalMLP(nn.Module):
    def __init__(self, in_features, hidden_dim=8):
        super(ClinicalMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        
    def forward(self, x):
        return self.net(x)

# ==========================================
# Bilinear Gated Feature Interaction network (BGFI)
# ==========================================
class BilinearGatedMultimodalNet(nn.Module):
    def __init__(self, num_clinical_features, mode="both", hidden_dim=64, clin_hidden_dim=8):
        super(BilinearGatedMultimodalNet, self).__init__()
        self.mode = mode
        self.wsi_dim = hidden_dim
        self.clin_dim = clin_hidden_dim
        
        self.wsi_net = ZoomMILWrapper(in_feat_dim=512, hidden_dim=hidden_dim)
        self.clin_net = ClinicalMLP(in_features=num_clinical_features, hidden_dim=clin_hidden_dim)

        # Add LayerNorm to stabilize clinical feature variance
        self.clin_encoder = nn.Sequential(
            nn.Linear(num_clinical_features, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, self.wsi_dim),
            nn.LayerNorm(self.wsi_dim)
        )

        # Add normalization after fusion for stable classifier input
        if mode == "both":
            self.fusion_norm = nn.LayerNorm(self.wsi_dim)

        if mode == "wsi":
            self.classifier = nn.Linear(self.wsi_dim, 1)
        elif mode == "clinical":
            self.classifier = nn.Linear(self.clin_dim, 1)
        elif mode == "both":
            self.classifier = nn.Linear(self.wsi_dim, 1)
        else:
            raise ValueError("Invalid mode")

        # Initialize classifier weights with a small gain for stable training
        nn.init.xavier_uniform_(self.classifier.weight, gain=0.1)

    def forward(self, wsi_feats, wsi_coords, clin_feat):
        aux_logits = None
        if self.mode == "wsi":
            h, aux_logits = self.wsi_net(wsi_feats, wsi_coords)
        elif self.mode == "clinical":
            h = self.clin_net(clin_feat)
        elif self.mode == "both":
            # WSI features
            wsi_feat, aux_logits = self.wsi_net(wsi_feats, wsi_coords)  # (B, d)

            # 1) Encode clinical features
            clin_mapped = self.clin_encoder(clin_feat)  # (B, d)

            # 2) Use tanh gating instead of sigmoid gating
            gate_weight = torch.tanh(clin_mapped)  # (B, d)

            # 3) Residual bilinear gating
            h = wsi_feat * (1.0 + gate_weight)
            
            # 4) Apply LayerNorm after fusion
            h = self.fusion_norm(h)
            
        logits = self.classifier(h)
        return logits, aux_logits

# ==========================================
# Dataset loader
# ==========================================
class UniversalOvarianDataset(Dataset):
    def __init__(self, csv_path, h5_dir, task="lymph", mode="both"):
        self.h5_dir = h5_dir
        self.task = task
        self.mode = mode

        # =================================================================
        # Clinical features: five-dimensional input
        # [age, menopause, log_ca125, log_he4, log_ca153]
        # =================================================================
        self.clinical_cols = ['Age', 'Menopause', 'Log_CA125', 'Log_HE4', 'Log_CA153']
        
        df = pd.read_csv(csv_path)

        if task == "lymph":
            df = df[df['LLM_Lymph_Metastasis'].isin([0, 1])].copy()
            self.labels = df['LLM_Lymph_Metastasis'].astype(int).values
        else:
            raise ValueError("Unsupported task")

        self.filenames = df['Matched_Filename'].apply(lambda x: str(x).replace('.svs', '.h5')).values

        # -----------------------------------------------------------------
        # Feature engineering: numeric cleaning and log1p transformation
        # -----------------------------------------------------------------
        def clean_numeric_series(series: pd.Series) -> pd.Series:
            if series is None:
                return pd.Series([np.nan] * len(df), index=df.index)
            if series.dtype == object:
                series = series.astype(str).str.extract(r'(\d+\.?\d*)')[0]
            return pd.to_numeric(series, errors='coerce')

        age = clean_numeric_series(df['年龄'] if '年龄' in df.columns else None)
        ca125 = clean_numeric_series(df['第一次CA125'] if '第一次CA125' in df.columns else None)
        he4 = clean_numeric_series(df['第一次人副睾蛋白'] if '第一次人副睾蛋白' in df.columns else None)
        ca153 = clean_numeric_series(df['第一次CA153'] if '第一次CA153' in df.columns else None)

        if '绝经时间' in df.columns:
            # Encoding rule: premenopausal = 0, otherwise = 1
            menopause = df['绝经时间'].apply(lambda x: 0.0 if '未绝经' in str(x).strip() else 1.0)
        else:
            menopause = pd.Series([np.nan] * len(df), index=df.index)

        df['Age'] = age
        df['Menopause'] = pd.to_numeric(menopause, errors='coerce')
        df['Log_CA125'] = np.log1p(ca125)
        df['Log_HE4'] = np.log1p(he4)
        df['Log_CA153'] = np.log1p(ca153)

        # -----------------------------------------------------------------
        # Median imputation instead of zero filling
        # -----------------------------------------------------------------
        df_clinical = df[self.clinical_cols].copy()
        imputer = SimpleImputer(strategy='median')
        self.clinical_features_raw = imputer.fit_transform(df_clinical).astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        clin_feat = torch.tensor(self.clinical_features_raw[idx], dtype=torch.float32)

        wsi_feats = []
        wsi_coords = []
        
        if self.mode in ["both", "wsi"]:
            h5_path = os.path.join(self.h5_dir, self.filenames[idx])
            mag_keys = ['2.5x', '5.0x', '10.0x'] 
            try:
                with h5py.File(h5_path, 'r') as hf:
                    for mag in mag_keys:
                        if f'{mag}_patches' in hf:
                            feat = np.array(hf[f'{mag}_patches'])
                            coords = np.array(hf[f'{mag}_coords'])
                            wsi_feats.append(torch.tensor(feat, dtype=torch.float32))
                            wsi_coords.append(torch.tensor(coords, dtype=torch.float32))
                        else:
                            wsi_feats.append(torch.zeros((1, 512), dtype=torch.float32))
                            wsi_coords.append(torch.zeros((1, 2), dtype=torch.float32))
            except Exception:
                for _ in range(3):
                    wsi_feats.append(torch.zeros((1, 512), dtype=torch.float32))
                    wsi_coords.append(torch.zeros((1, 2), dtype=torch.float32))
        else:
            for _ in range(3):
                wsi_feats.append(torch.empty(0))
                wsi_coords.append(torch.empty(0))
        
        return wsi_feats, wsi_coords, clin_feat, label


class ClinicalScaledDataset(Dataset):
    """Apply fold-wise scaling to clinical features using an externally fitted scaler."""

    def __init__(self, base_dataset: Dataset, scaler: Optional[StandardScaler], mode: str):
        self.base = base_dataset
        self.scaler = scaler
        self.mode = mode

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        wsi_feats, wsi_coords, clin_feat, label = self.base[idx]
        if self.mode in ["both", "clinical"] and self.scaler is not None:
            clin_np = clin_feat.numpy().reshape(1, -1)
            clin_feat = torch.tensor(self.scaler.transform(clin_np)[0], dtype=torch.float32)
        else:
            # Return a zero vector when clinical features are not used
            clin_feat = torch.zeros_like(clin_feat)
        return wsi_feats, wsi_coords, clin_feat, label

# ==========================================
# Main experiment controller
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the BGFI model.")
    parser.add_argument("--csv_path", type=str, default="./data/sample_clinical_template.csv",
                        help="Path to the patient-level clinical CSV file.")
    parser.add_argument("--h5_dir", type=str, default="./features",
                        help="Directory containing extracted WSI feature H5 files.")
    parser.add_argument("--task", type=str, default="lymph", choices=["lymph"],
                        help="Prediction task.")
    parser.add_argument("--mode", type=str, default="both", choices=["both", "wsi", "clinical"],
                        help="Input modality setting.")
    parser.add_argument("--epochs", type=int, default=25,
                        help="Maximum number of training epochs.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for patient-level cross-validation splitting.")
    args = parser.parse_args()

    TASK = args.task
    MODE = args.mode
    CSV_PATH = args.csv_path
    H5_DIR = args.h5_dir
    max_epochs = args.epochs

    print(f"\nStarting BGFI experiment | Task: {TASK.upper()} | Mode: {MODE.upper()}")
    print(f"Clinical CSV: {CSV_PATH}")
    print(f"WSI feature directory: {H5_DIR}")
    
    full_dataset = UniversalOvarianDataset(csv_path=CSV_PATH, h5_dir=H5_DIR, task=TASK, mode=MODE)
    expected_clinical_feats = 5
    if len(full_dataset.clinical_cols) != expected_clinical_feats:
        raise ValueError(
            f"Current clinical feature dimension = {len(full_dataset.clinical_cols)}, but expected {expected_clinical_feats}."
            "Please check UniversalOvarianDataset.clinical_cols and feature engineering."
        )
    num_clinical_feats = expected_clinical_feats
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    
    fold_aucs = []
    y_true_all = []
    y_pred_prob_all = []
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros(len(full_dataset)), full_dataset.labels)):
        print(f"\n--- Fold {fold+1} training started ---")

        # Use the complete training split without inner validation or early stopping
        train_sub = Subset(full_dataset, train_idx)
        test_sub = Subset(full_dataset, test_idx)

        # Fit the scaler only on the training indices of each fold to avoid leakage
        scaler = None
        if MODE in ["both", "clinical"]:
            scaler = StandardScaler()
            clin_train = full_dataset.clinical_features_raw[train_idx]
            scaler.fit(clin_train)

        train_sub = ClinicalScaledDataset(train_sub, scaler=scaler, mode=MODE)
        test_sub = ClinicalScaledDataset(test_sub, scaler=scaler, mode=MODE)

        train_loader = DataLoader(train_sub, batch_size=1, shuffle=True)
        test_loader = DataLoader(test_sub, batch_size=1, shuffle=False)
        
        # Initialize the BGFI model
        model = BilinearGatedMultimodalNet(num_clinical_features=num_clinical_feats, mode=MODE)
        model = model.to(device)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
        # Use cosine annealing for smoother learning-rate decay
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
        pos_weight_val = torch.tensor([1.4], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_val)

        accumulation_steps = 8  # Simulate batch_size = 8

        for epoch in range(max_epochs):
            model.train()
            train_loss = 0

            optimizer.zero_grad()

            for i, (wsi_feats, wsi_coords, clin_feat, label) in enumerate(train_loader):
                if MODE in ['both', 'wsi']:
                    wsi_feats = [f.to(device) for f in wsi_feats]
                    wsi_coords = [c.to(device) for c in wsi_coords]
                else:
                    wsi_feats, wsi_coords = None, None

                if MODE in ['both', 'clinical']:
                    clin_feat = clin_feat.to(device)
                else:
                    clin_feat = None

                label = label.unsqueeze(1).to(device)

                logits, aux_logits = model(wsi_feats, wsi_coords, clin_feat)

                main_loss = criterion(logits, label)
                if aux_logits is not None:
                    aux_loss = criterion(aux_logits, label)
                    raw_loss = main_loss + 0.5 * aux_loss
                else:
                    raw_loss = main_loss

                loss = raw_loss / accumulation_steps
                loss.backward()

                # Update parameters only after the required accumulation steps
                if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader):
                    optimizer.step()
                    optimizer.zero_grad()

                train_loss += raw_loss.item()

            # Update learning rate
            scheduler.step()

            print(f"Epoch [{epoch+1}/{max_epochs}] Loss: {train_loss/len(train_loader):.4f}")

        # ==========================================
        # Find the Youden-index threshold on the training set
        # ==========================================
        model.eval()
        train_preds_for_thresh, train_labels_for_thresh = [], []
        with torch.no_grad():
            for wsi_feats, wsi_coords, clin_feat, label in train_loader:
                if MODE in ['both', 'wsi']:
                    wsi_feats = [f.to(device) for f in wsi_feats]
                    wsi_coords = [c.to(device) for c in wsi_coords]
                else:
                    wsi_feats, wsi_coords = None, None

                if MODE in ['both', 'clinical']:
                    clin_feat = clin_feat.to(device)
                else:
                    clin_feat = None

                logits, _ = model(wsi_feats, wsi_coords, clin_feat)
                prob = torch.sigmoid(logits).cpu().numpy()[0][0]
                train_preds_for_thresh.append(prob)
                train_labels_for_thresh.append(label.item())

        # Compute the fold-specific optimal Youden threshold from the training set
        fpr_tr, tpr_tr, thresholds_tr = roc_curve(train_labels_for_thresh, train_preds_for_thresh)
        fold_optimal_threshold = thresholds_tr[np.argmax(tpr_tr - fpr_tr)]
        print(f"Fold {fold+1}: training-set locked threshold = {fold_optimal_threshold:.4f}")

        # ==========================================
        # Apply the locked threshold to the unseen test set
        # ==========================================
        model.eval()
        test_preds, test_labels, test_preds_binary = [], [], []
        with torch.no_grad():
            for wsi_feats, wsi_coords, clin_feat, label in test_loader:
                if MODE in ['both', 'wsi']:
                    wsi_feats = [f.to(device) for f in wsi_feats]
                    wsi_coords = [c.to(device) for c in wsi_coords]
                else:
                    wsi_feats, wsi_coords = None, None

                if MODE in ['both', 'clinical']:
                    clin_feat = clin_feat.to(device)
                else:
                    clin_feat = None

                logits, _ = model(wsi_feats, wsi_coords, clin_feat)
                prob = torch.sigmoid(logits).cpu().numpy()[0][0]
                test_preds.append(prob)
                test_labels.append(label.item())
                # Binarize predictions using the training-set threshold
                test_preds_binary.append(1 if prob >= fold_optimal_threshold else 0)

        try:
            test_auc = roc_auc_score(test_labels, test_preds)
        except ValueError:
            test_auc = 0.5

        fold_aucs.append(test_auc)
        print(f"Fold {fold+1}: outer-test AUC={test_auc:.4f}; binary predictions saved using threshold {fold_optimal_threshold:.4f}")

        y_true_all.extend(test_labels)
        y_pred_prob_all.extend(test_preds)

        # ==========================================
        # Save the model weights from the final epoch of the current fold
        # ==========================================
        save_name = f"BestModel_{TASK}_{MODE}_Fold{fold+1}_Epoch{max_epochs}.pth"
        torch.save(model.state_dict(), save_name)
        print(f"Fold {fold+1} model weights saved to: {save_name}\n")
        
    print(f"\nBGFI experiment completed. Task: {TASK}, mode: {MODE}. 5-fold mean AUC: {np.mean(fold_aucs):.4f} +/- {np.std(fold_aucs):.4f}")

    # Aggregate predictions from all folds and report clinical metrics using the Youden threshold
    try:
        metrics = calculate_clinical_metrics(y_true_all, y_pred_prob_all)
        print("\nAggregated 5-fold clinical metrics using the Youden threshold:")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
    except ValueError as e:
        print(f"\nUnable to compute aggregated clinical metrics: {e}")

if __name__ == "__main__":
    main()