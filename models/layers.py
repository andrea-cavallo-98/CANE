"""
Covariance filters, the building blocks of VNNs and CANEs.

A covariance filter of order K maps a node signal X (T samples, N nodes, F_in features) to
    U = sum_{k=0}^{K} C^k X H_k + b,
where C is an N x N (normalized) covariance matrix and H_k are F_in x F_out filter taps.
    CovFilter:  one filter bank on one covariance matrix (VF, used by VNNs and by the in-view stage of CANEs)
    CCAFilter:  one filter bank per view, view i filtered on its own matrix C_i (CVF, cross-view stage of CANEs,
                where C_i = A_ii is computed from the cross-view covariance A_12)
"""
import math
import torch
from torch import nn


def filter_init_stdv(H, K):
    """Half-width of the uniform initialization of the filter taps H (..., K + 1, F_in): 1 / sqrt(F_in (K + 1))."""
    return 1. / math.sqrt(H.shape[-1] * H.shape[-2])


def filtering_vnn(X, H, C, bias=None):
    """
    Covariance filtering of X (T, N, F_in) on C (N, N) with taps H (F_out, K + 1, F_in); returns (T, N, F_out).
    """
    F_out, K, F_in = H.shape            # K here is the number of taps (filter order + 1)
    T, N, _ = X.shape

    Z = [X.clone()]
    for k in range(K - 1):
        X = torch.matmul(C, X)
        Z.append(X.clone())
    Z = torch.stack(Z)                  # (K, T, N, F_in): C^k X for k = 0, ..., K - 1

    U = H.reshape(F_out, K * F_in) @ Z.permute((0, 3, 1, 2)).reshape((K * F_in, N * T))
    U = U.reshape((F_out, T, N)).permute((1, 2, 0))   # (T, N, F_out)

    if bias is not None:
        U = U + bias
    return U


def filtering(X_list, H_list, C_list, bias=None):
    """Covariance filtering of every view X_list[i] on its own matrix C_list[i] with taps H_list[i]."""
    return [filtering_vnn(X, H, C, bias=bias) for X, H, C in zip(X_list, H_list, C_list)]


class CovFilter(nn.Module):
    """
    Covariance filter bank (VF): in_feat input features, out_feat output features, order K (K + 1 taps).
    """

    def __init__(self, in_feat, out_feat, K, bias=True):
        super().__init__()
        self.K = K
        self.H = nn.parameter.Parameter(torch.Tensor(out_feat, K + 1, in_feat))
        if bias:
            self.bias = nn.parameter.Parameter(torch.Tensor(out_feat))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = filter_init_stdv(self.H, self.K)
        self.H.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, X, C):
        return filtering_vnn(X, self.H, C, bias=self.bias)


class CCAFilter(nn.Module):
    """
    Cross-view filter bank (CVF): one filter bank per view (n_views x out_feat x (K + 1) x in_feat taps, one bias shared
    by the views); view i is filtered on its own matrix (A_ii in the cross-view stage of a CANE).
    """

    def __init__(self, in_feat, out_feat, K, bias=True, n_views=2):
        super().__init__()
        self.K = K
        self.H = nn.parameter.Parameter(torch.Tensor(n_views, out_feat, K + 1, in_feat))
        if bias:
            self.bias = nn.parameter.Parameter(torch.Tensor(out_feat))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = filter_init_stdv(self.H, self.K)
        self.H.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, X, C):
        return filtering(X, self.H, C, bias=self.bias)
