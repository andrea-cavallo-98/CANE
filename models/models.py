"""
CANE (CAnonical correlation NEural network) and VNN (coVariance Neural Network).

Tensors are (T samples, N nodes, F features); a view is a list entry, covariance matrices are N x N.

CANE (class CCANN):
    in-view stage     per view, a linear VNN of L_v covariance-filter layers on the in-view covariance C_ii (VFs)
    cross-view stage  L_c layers of cross-view filters (CVFs): view i is filtered on A_ii, where
                          A_12 = sum_f Z_1^f (Z_2^f)^T / (T F),   A_11 = A_12 A_12^T,   A_22 = A_12^T A_12
                      and Z_i are the in-view outputs; A_11, A_22 are normalized by their trace. During training
                      A_12 is computed from the in-view outputs of the full training set (in-view dropout disabled),
                      for validation / test from the full training set as well.
    readout           node embeddings of both views concatenated ("cat") and fed to an MLP
Ablations (ablation_type): "in_view" keeps only the in-view stage (the readout takes the concatenated in-view
outputs); "cross_view" keeps only the cross-view stage, with the in-view stage replaced by the CCA whitening
(N_i C_ii)^{-1/2}, so that A_12 is the whitened cross-view covariance of CCA.

Note: every covariance-filter layer owns a BatchNorm1d and a LayerNorm module, also when they are not used (no
normalization / --use_layer_norm False); they are counted in the reported numbers of trainable parameters.
"""
import torch
from torch import nn
import torch.nn.functional as F
from copy import deepcopy
from models.layers import CCAFilter, CovFilter
from utils.utils import normalize_cov


class GraphLayerNorm(nn.Module):
    """
    Per-sample layer normalization over all nodes and features of a (T, N, F) tensor: mean and variance are computed
    over (N, F) for every sample, the affine parameters are per feature (shared by all nodes), so the operation is
    permutation equivariant over the nodes.
    """
    def __init__(self, n_features, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n_features))
        self.bias = nn.Parameter(torch.zeros(n_features))

    def forward(self, x):
        mu = x.mean(dim=(1, 2), keepdim=True)
        var = x.var(dim=(1, 2), keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(var + self.eps) * self.weight + self.bias


def make_layer_norm(n_features, ln_type):
    """ln_type 'graph': GraphLayerNorm (used in the experiments); 'node': nn.LayerNorm over the features of each node."""
    if ln_type == "node":
        return nn.LayerNorm(n_features)
    if ln_type == "graph":
        return GraphLayerNorm(n_features)
    raise NotImplementedError(f"layer norm type {ln_type} not available")


def init_linear(m):
    """Xavier-uniform weights and bias 0.01 for the hidden layers of the readout MLPs."""
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.01)


def readout(outs, node_readout):
    """Aggregate the node embeddings (T, N, F) of every tensor in outs into (T, *) vectors."""
    if node_readout == "cat":
        return [x.reshape([x.shape[0], -1]) for x in outs]
    if node_readout == "mean":
        return [x.mean(1) for x in outs]
    raise NotImplementedError(f"Node readout {node_readout} not implemented")


class CCANN(nn.Module):
    """
    CANE. hidden_vnn_sizes: output sizes of the L_v in-view layers; hidden_sizes: [in-view output size] + output sizes
    of the L_c cross-view layers; hidden_mlp_sizes: [F, h_1, ...] where F is the embedding size per node (the readout
    input size is F (N1 + N2) for the "cat" readout) and h_l are the hidden sizes of the readout MLP.
    """
    def __init__(self, input_size, output_size, hidden_sizes, hidden_mlp_sizes, hidden_vnn_sizes, K, bias=True,
                 dropout=0.0, node_readout="cat", device="cpu", use_batch_norms=False, use_layer_norms=False,
                 task="classification", N1=0, N2=0, ablation_type=None, cross_norm="trace", ln_type="graph"):
        super().__init__()
        assert ablation_type in (None, "None", "in_view", "cross_view"), ablation_type
        self.ablation_type = None if ablation_type == "None" else ablation_type
        self.dropout = dropout
        self.nonlinearity = nn.LeakyReLU(0.1)
        self.node_readout = node_readout
        self.device = device
        self.use_batch_norms = use_batch_norms
        self.use_layer_norms = use_layer_norms
        self.task = task
        self.cross_norm = cross_norm
        self.logSoftmax = nn.LogSoftmax(dim=1)
        self.layer_norms = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        hidden_sizes = list(hidden_sizes)

        # in-view stage: one linear VNN per view (not built for the cross-view ablation)
        self.whitening_vnns = nn.ModuleList()
        for _ in range(2 if self.ablation_type != "cross_view" else 0):
            self.whitening_vnns.append(LinearVNN(input_size=input_size, hidden_sizes=hidden_vnn_sizes, K=K, bias=bias,
                                                 dropout=0.0, device=device).to(device))
        if self.ablation_type == "cross_view":          # the cross-view stage acts on the (whitened) input features
            hidden_sizes[0] = input_size

        # cross-view stage (not built for the in-view ablation)
        self.gfl = nn.ModuleList()
        if self.ablation_type != "in_view":
            for l in range(1, len(hidden_sizes)):
                self.gfl.append(CCAFilter(hidden_sizes[l - 1], hidden_sizes[l], K, bias=bias, n_views=2))
                self.batch_norms.append(nn.BatchNorm1d(hidden_sizes[l]).to(self.device))
                self.layer_norms.append(make_layer_norm(hidden_sizes[l], ln_type).to(self.device))

        # readout MLP
        hidden_mlp_sizes = deepcopy(list(hidden_mlp_sizes))
        hidden_mlp_sizes[0] = hidden_mlp_sizes[0] * ((N1 + N2) if node_readout == "cat" else 2)
        self.mlp = nn.ModuleList()
        for l in range(1, len(hidden_mlp_sizes)):
            self.mlp.append(nn.Linear(hidden_mlp_sizes[l - 1], hidden_mlp_sizes[l]))
            init_linear(self.mlp[-1])
        self.mlp.append(nn.Linear(hidden_mlp_sizes[-1], output_size))

    @staticmethod
    def cca_whitening(C, rel_eps=1e-6):
        """CCA whitening matrix (N C)^{-1/2} of a trace-normalized in-view covariance C (cross-view ablation); N C has
        mean eigenvalue 1, eigenvalues are floored at rel_eps * lambda_max for numerical safety only."""
        lam, V = torch.linalg.eigh((C + C.T) / 2 * C.shape[0])
        lam = lam.clamp(min=rel_eps * lam.max())
        return V @ torch.diag(lam.rsqrt()) @ V.T

    def inview(self, X, C_cov):
        """In-view stage applied to the list of views X."""
        if self.ablation_type == "cross_view":
            return [torch.einsum("nm,tmf->tnf", self.cca_whitening(C), x) for x, C in zip(X, C_cov)]
        return [vnn(x, C) for x, C, vnn in zip(X, C_cov, self.whitening_vnns)]

    def cross_from_inview(self, Z):
        """[A11, A22] from the in-view outputs Z (list of (T, N_i, F) tensors), every feature an additional sample."""
        Zs = [z.permute((0, 2, 1)).reshape(-1, z.shape[1]) for z in Z]
        A12 = Zs[0].T @ Zs[1] / Zs[1].shape[0]
        return [normalize_cov(A12 @ A12.T, self.cross_norm), normalize_cov(A12.T @ A12, self.cross_norm)]

    def compute_cross(self, X, C_cov):
        """[A11, A22] computed from the data X (the full training set) with the in-view stage in evaluation mode;
        None for the in-view ablation (no cross-view stage)."""
        if self.ablation_type == "in_view":
            return None
        was_training = self.training
        for vnn in self.whitening_vnns:
            vnn.eval()
        C_cross = self.cross_from_inview(self.inview(X, C_cov))
        if was_training:
            for vnn in self.whitening_vnns:
                vnn.train()
        return C_cross

    def forward(self, X, C_cov, C_cross=None, ret_emb=False, X_full=None):
        """
        X:        list of the two views, each (T, N_i, F_in)
        C_cov:    list of the two (normalized) in-view covariances
        C_cross:  [A11, A22]; if None, computed from X_full (the full training set) if given, else from the batch X
        ret_emb:  return the readout input (concatenated node embeddings of both views) instead of the prediction
        Returns (prediction, [A11, A22]): log-probabilities (classification) or values (regression).
        """
        X = self.inview(X, C_cov)
        if self.ablation_type != "in_view" and C_cross is None:
            C_cross = self.compute_cross(X_full, C_cov) if X_full is not None else self.cross_from_inview(X)

        for i, gf in enumerate(self.gfl):
            X = gf(X, C_cross)
            if self.use_batch_norms:
                X = [self.batch_norms[i](x.permute((1, 2, 0))).permute((2, 0, 1)) for x in X]
            if self.use_layer_norms:
                X = [self.layer_norms[i](x) for x in X]
            X = [self.nonlinearity(x) for x in X]
            X = [F.dropout(x, p=self.dropout, training=self.training) for x in X]

        X = torch.cat(readout(X, self.node_readout), dim=1)
        if ret_emb:
            return X
        for i, l in enumerate(self.mlp):
            X = l(X)
            if i < len(self.mlp) - 1:
                X = self.nonlinearity(X)
                X = F.dropout(X, p=self.dropout, training=self.training)
        X = self.logSoftmax(X) if self.task == "classification" else X.squeeze(-1)
        return X, C_cross


class LinearVNN(nn.Module):
    """Linear VNN (stack of covariance filters without nonlinearity): the in-view stage of a CANE."""
    def __init__(self, input_size, hidden_sizes, K, bias=True, dropout=0.0, device="cpu"):
        super().__init__()
        self.dropout = dropout
        self.layer_norms = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.gfl = nn.ModuleList()
        sizes = [input_size] + list(hidden_sizes)
        for l in range(1, len(sizes)):
            self.gfl.append(CovFilter(sizes[l - 1], sizes[l], K, bias=bias))
            self.batch_norms.append(nn.BatchNorm1d(sizes[l]).to(device))       # not used (see module docstring)
            self.layer_norms.append(make_layer_norm(sizes[l], "node").to(device))

    def forward(self, X, C):
        for gf in self.gfl:
            X = F.dropout(gf(X, C), p=self.dropout, training=self.training)
        return X


class VNN(nn.Module):
    """
    VNN: L covariance-filter layers (sizes hidden_sizes) with LeakyReLU(0.1), node readout and MLP readout;
    hidden_mlp_sizes = [F, h_1, ...] as for CCANN, N = number of nodes (for the "cat" readout).
    """
    def __init__(self, input_size, output_size, hidden_sizes, hidden_mlp_sizes, K, bias=True, dropout=0.0,
                 node_readout="cat", device="cpu", use_batch_norms=False, use_layer_norms=False,
                 task="classification", N=0, ln_type="graph"):
        super().__init__()
        self.dropout = dropout
        self.nonlinearity = nn.LeakyReLU(0.1)
        self.node_readout = node_readout
        self.device = device
        self.use_batch_norms = use_batch_norms
        self.use_layer_norms = use_layer_norms
        self.task = task
        self.logSoftmax = nn.LogSoftmax(dim=1)
        self.layer_norms = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        self.gfl = nn.ModuleList()
        sizes = [input_size] + list(hidden_sizes)
        for l in range(1, len(sizes)):
            self.gfl.append(CovFilter(sizes[l - 1], sizes[l], K, bias=bias))
            self.batch_norms.append(nn.BatchNorm1d(sizes[l]).to(self.device))
            self.layer_norms.append(make_layer_norm(sizes[l], ln_type).to(self.device))

        hidden_mlp_sizes = deepcopy(list(hidden_mlp_sizes))
        if node_readout == "cat":
            hidden_mlp_sizes[0] = hidden_mlp_sizes[0] * N
        self.mlp = nn.ModuleList()
        for l in range(1, len(hidden_mlp_sizes)):
            self.mlp.append(nn.Linear(hidden_mlp_sizes[l - 1], hidden_mlp_sizes[l]))
            init_linear(self.mlp[-1])
        self.mlp.append(nn.Linear(hidden_mlp_sizes[-1], output_size))

    def forward(self, X, C, ret_emb=False):
        """X: (T, N, F_in), C: (N, N) normalized covariance. ret_emb: return the readout input."""
        for i, gf in enumerate(self.gfl):
            X = gf(X, C)
            if self.use_batch_norms:
                X = self.batch_norms[i](X.permute((1, 2, 0))).permute((2, 0, 1))
            if self.use_layer_norms:
                X = self.layer_norms[i](X)
            X = self.nonlinearity(X)
            X = F.dropout(X, p=self.dropout, training=self.training)

        X = readout([X], self.node_readout)[0]
        if ret_emb:
            return X
        for i, l in enumerate(self.mlp):
            X = l(X)
            if i < len(self.mlp) - 1:
                X = self.nonlinearity(X)
                X = F.dropout(X, p=self.dropout, training=self.training)
        return self.logSoftmax(X) if self.task == "classification" else X.squeeze(-1)
