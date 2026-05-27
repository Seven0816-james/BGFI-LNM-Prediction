import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dgl.nn.pytorch import GATConv  # GAT layer
import dgl

# =============================================================================
# DifferentiableTopK implementation
# =============================================================================
class DifferentiableTopK(nn.Module):
    def __init__(self, k, sigma=0.1):
        super(DifferentiableTopK, self).__init__()
        self.k = k
        self.sigma = sigma

    def forward(self, scores, x):
        n_scores = scores.shape[0]
        n_x = x.shape[0]
        
        if n_x > n_scores:
            factor = n_x // n_scores
            scores = scores.repeat_interleave(factor, dim=0)
            
        k = min(self.k, n_x)
        _, topk_indices = torch.topk(scores.flatten(), k)
        
        P = torch.zeros(k, n_x).to(scores.device)
        P.scatter_(1, topk_indices.unsqueeze(1), 1.0)
        
        return P

# =============================================================================
# Dual-stream interaction attention
# =============================================================================
class DualStreamAttention(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, dropout=0.25):
        super(DualStreamAttention, self).__init__()
        
        self.selector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

        self.enhancer = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, in_dim)
        )
        
        self.norm = nn.LayerNorm(in_dim)

    def forward(self, x, temperature=0.5, top_p=0.5):
        """
        Args:
            x: (N, D) patch features
            temperature: temperature parameter for scaling attention scores
            top_p: top-p filtering threshold for reducing low-weight patch contribution
        """
        A = self.selector(x)  # (N, 1)
        
        # Adaptive temperature: lower temperature for larger patch sets
        n_patches = x.shape[0]
        adaptive_temp = temperature * max(0.1, 1.0 / (n_patches / 100.0))  # decrease temperature as patch count increases
        A = A / adaptive_temp
        
        # Soft top-p filtering: down-weight low-attention patches instead of zeroing them
        if top_p < 1.0:
            A_sorted, A_indices = torch.sort(A.flatten(), descending=True)
            A_softmax_sorted = torch.softmax(A_sorted, dim=0)
            cumsum = torch.cumsum(A_softmax_sorted, dim=0)
            
            # Find the cutoff position where cumulative probability exceeds top_p
            cutoff_idx = torch.where(cumsum > top_p)[0]
            if len(cutoff_idx) > 0:
                cutoff_idx = max(cutoff_idx[0].item(), int(n_patches * 0.05))  # keep at least 5% of patches
            else:
                cutoff_idx = n_patches
            
            # Keep top-p scores and strongly down-weight the remaining scores
            scale = torch.ones_like(A)
            scale[A_indices[cutoff_idx:]] = 0.01  # down-weight while preserving gradients
            A = A * scale
        
        A = torch.softmax(A, dim=0)  # final normalization
        
        h_enhanced = self.enhancer(x)
        h = self.norm(x + h_enhanced) 
        
        return A, h

# =============================================================================
# Graph aggregator
# =============================================================================
class GraphAggregator(nn.Module):
    def __init__(self, in_dim, out_dim, n_heads=4, dropout=0.25):
        super().__init__()
        # Use a graph attention network to model spatial neighborhood relationships
        self.gat = GATConv(in_dim, out_dim // n_heads, n_heads, activation=F.relu)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, features, coords, k_neighbors=8):
        # 1. Move coordinates to CPU for k-NN graph construction
        # Graph aggregator implementation
        coords_cpu = coords.detach().cpu().numpy() 
        features_cpu = features.detach().cpu().numpy()
        
        # Ensure k_neighbors does not exceed the number of available samples
        n_samples = features.shape[0] # current patch count
        k_neighbors = min(k_neighbors, n_samples - 1) # number of neighbors must be smaller than n_samples

        # Skip graph construction if too few patches are available
        if k_neighbors < 2:
            # keep at least one feature to avoid downstream errors
            return torch.mean(features.to(features.device), dim=0, keepdim=True) 
        
        # 2. Build a k-NN graph
        # Find the k nearest neighbors for each patch using Euclidean distance
        # Connect spatially adjacent patches
        from sklearn.neighbors import NearestNeighbors
        # Use the dynamically adjusted k_neighbors
        knn = NearestNeighbors(n_neighbors=k_neighbors, algorithm='ball_tree').fit(coords_cpu)
        _, indices = knn.kneighbors(coords_cpu)
        
        # 3. Construct the DGL graph
        src_nodes = np.repeat(np.arange(features.shape[0]), k_neighbors)
        dst_nodes = indices.flatten()
        
        # DGL graph construction
        g = dgl.graph((src_nodes, dst_nodes), num_nodes=features.shape[0])
        g = dgl.to_simple(g) # remove self-loops and duplicate edges
        g = dgl.add_self_loop(g)

        # 4. Move graph back to the feature device
        g = g.to(features.device)
        
        # 5. GAT forward pass
        # features shape: (N, D)
        h = self.gat(g, features) # GAT output shape: (N, out_dim)
        h = h.view(features.shape[0], -1) # flatten multi-head output
        h = self.dropout(h)  # apply dropout
        
        # 6. Global pooling to obtain the WSI-level representation
        # Mean pooling is used for global aggregation
        h_global = torch.mean(h, dim=0, keepdim=True) # (1, out_dim)
        
        return h_global

# =============================================================================
# Main ZoomMIL model with dual-stream attention and GNN aggregation
# =============================================================================
class ZoomMIL(nn.Module):
    def __init__(self, in_feat_dim, n_cls, k_sample=6, k_sigma=0.002, drop_out=None, **kwargs):
        super(ZoomMIL, self).__init__()
        
        self.k_sample = k_sample
        self.k_sigma = k_sigma
        self.in_feat_dim = in_feat_dim
        
        if drop_out is None:
            drop_out = kwargs.get('dropout', 0.25)
        
        # Default dimensionality reduction to limit model capacity
        out_feat_dim = kwargs.get('hidden_feat_dim', 64)

        # Patch dropout: randomly drop patches during training
        # patch_drop_min and patch_drop_max can be overridden externally
        self.patch_drop_min = float(kwargs.get('patch_drop_min', 0.2))
        self.patch_drop_max = float(kwargs.get('patch_drop_max', 0.3))
        self.patch_drop_min_keep = int(kwargs.get('patch_drop_min_keep', 8))

        # 1. Feature projection
        self.fc_low_mag = nn.Sequential(nn.Linear(in_feat_dim, out_feat_dim), nn.ReLU())
        self.fc_mid_mag = nn.Sequential(nn.Linear(in_feat_dim, out_feat_dim), nn.ReLU())
        self.fc_high_mag = nn.Sequential(nn.Linear(in_feat_dim, out_feat_dim), nn.ReLU())

        # 2. Dual-stream attention
        self.attention_low = DualStreamAttention(out_feat_dim, hidden_dim=128, dropout=drop_out)
        self.attention_mid = DualStreamAttention(out_feat_dim, hidden_dim=128, dropout=drop_out)
        self.attention_high = DualStreamAttention(out_feat_dim, hidden_dim=128, dropout=drop_out)

        # 3. Top-K module
        self.top_k_module = DifferentiableTopK(k=k_sample, sigma=k_sigma)

        # 4. Graph aggregators with dropout
        self.graph_aggregator_low = GraphAggregator(out_feat_dim, out_feat_dim, n_heads=4, dropout=drop_out)
        self.graph_aggregator_mid = GraphAggregator(out_feat_dim, out_feat_dim, n_heads=4, dropout=drop_out)
        self.graph_aggregator_high = GraphAggregator(out_feat_dim, out_feat_dim, n_heads=4, dropout=drop_out)

        # 5. Classifier
        self.classifier = nn.Sequential(
            nn.Linear(out_feat_dim, n_cls)
        )

        # Auxiliary classifier based on top-attended high-magnification patches
        self.n_cls = n_cls
        self.aux_classifier = nn.Linear(out_feat_dim, n_cls)

    def _apply_patch_dropout(self, feats, coords):
        """Apply patch-level dropout during training while keeping features and coordinates aligned."""
        if not self.training:
            return feats, coords

        if self.patch_drop_max <= 0 or self.patch_drop_min <= 0:
            return feats, coords

        if feats is None or coords is None:
            return feats, coords

        if feats.dim() != 2 or coords.dim() != 2:
            return feats, coords

        n = feats.shape[0]
        if n <= 1:
            return feats, coords

        drop_p = float(np.random.uniform(self.patch_drop_min, self.patch_drop_max))
        keep_mask = (torch.rand(n, device=feats.device) > drop_p)

        # Keep a minimum number of patches to avoid downstream errors
        min_keep = max(1, min(self.patch_drop_min_keep, n))
        if int(keep_mask.sum().item()) < min_keep:
            keep_idx = torch.randperm(n, device=feats.device)[:min_keep]
            keep_mask = torch.zeros(n, dtype=torch.bool, device=feats.device)
            keep_mask[keep_idx] = True

        return feats[keep_mask], coords[keep_mask]
    
    # Helper function for device relocation
    def relocate(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        
    def forward(self, x, coords):
        x1, x2, x3 = x
        coords1, coords2, coords3 = coords
        
        x1 = x1.squeeze(0)
        x2 = x2.squeeze(0)
        x3 = x3.squeeze(0)
        
        coords1 = coords1.squeeze(0)
        coords2 = coords2.squeeze(0)
        coords3 = coords3.squeeze(0)

        # ===== Patch dropout during training =====
        x1, coords1 = self._apply_patch_dropout(x1, coords1)
        x2, coords2 = self._apply_patch_dropout(x2, coords2)
        x3, coords3 = self._apply_patch_dropout(x3, coords3)

        # --- Low Mag ---
        h_low = self.fc_low_mag(x1)
        A_low, h_low = self.attention_low(h_low, temperature=0.5, top_p=0.3)  # keep top 30%
        h_low_global_att = torch.mm(A_low.transpose(0, 1), h_low) 
        
        # Use graph aggregation to capture spatial information
        h_low_global_gnn = self.graph_aggregator_low(h_low, coords1)
        h_low_global = h_low_global_att + h_low_global_gnn

        # --- Mid magnification: soft attention and top-p filtering ---
        h_mid = self.fc_mid_mag(x2)  # process all x2 patches
        A_mid, h_mid = self.attention_mid(h_mid, temperature=0.5, top_p=0.2)  # keep top 20%
        h_mid_global_att = torch.mm(A_mid.transpose(0, 1), h_mid)  # soft aggregation
        
        # Apply graph aggregation to attention-selected patches
        # Build the graph only for patches with above-mean attention weights
        mid_mask = (A_mid > A_mid.mean()).squeeze()
        if mid_mask.sum() > 10:  # require at least 10 patches for GNN aggregation
            h_mid_for_gnn = h_mid[mid_mask]
            coords_mid_for_gnn = coords2[mid_mask]
            h_mid_global_gnn = self.graph_aggregator_mid(h_mid_for_gnn, coords_mid_for_gnn)
        else:
            h_mid_global_gnn = torch.zeros_like(h_mid_global_att)
        h_mid_global = h_mid_global_att + h_mid_global_gnn

        # --- High magnification: soft attention and top-p filtering ---
        h_high = self.fc_high_mag(x3)  # process all x3 patches
        A_high, h_high = self.attention_high(h_high, temperature=0.5, top_p=0.1)  # keep top 10%
        h_high_global_att = torch.mm(A_high.transpose(0, 1), h_high)  # soft aggregation
        
        # Apply graph aggregation to attention-selected patches
        high_mask = (A_high > A_high.mean()).squeeze()
        if high_mask.sum() > 10:
            h_high_for_gnn = h_high[high_mask]
            coords_high_for_gnn = coords3[high_mask]
            h_high_global_gnn = self.graph_aggregator_high(h_high_for_gnn, coords_high_for_gnn)
        else:
            h_high_global_gnn = torch.zeros_like(h_high_global_att)
        h_high_global = h_high_global_att + h_high_global_gnn

        # --- Fusion ---
        h_final = h_low_global + h_mid_global + h_high_global
        
        # --- Classification ---
        logits = self.classifier(h_final)
        Y_hat = torch.topk(logits, 1, dim=1)[1]
        Y_prob = F.softmax(logits, dim=1)

        # =============================================================
        # Auxiliary supervision head based on high-magnification attention weights
        # =============================================================
        if h_high.shape[0] > 0:
            k_aux = min(3, h_high.shape[0])
            topk_idx = torch.topk(A_high.squeeze(), k_aux).indices
            topk_feats = h_high[topk_idx].mean(dim=0, keepdim=True)
            aux_logits = self.aux_classifier(topk_feats)
        else:
            aux_logits = torch.zeros(1, self.n_cls, device=logits.device)

        return logits, Y_prob, Y_hat, A_high, aux_logits