"""
Finite-sample stability protocol (paper, Sec. "Stability Results"), used by train_cane.py, train_vnn.py and
train_baselines.py (CCA + readout) with --stability True.

After training (best checkpoint of fold `it`) the model is kept fixed. For nested random subsets of the fold's training
set of increasing size (10, 10 + n // 20, 10 + 2 (n // 20), ..., and n samples) the covariances are re-estimated on the
subset only (in-view covariances and, for CANE, the cross-view matrices from the in-view outputs of the subset; for
CCA the CCA projections are refitted) and the fixed model is evaluated on the test set. Tracked: the test metric
(MAE / accuracy) and the relative perturbation of the test embeddings ||E_subset - E_full||_F / ||E_full||_F, where the
embeddings are the inputs of the readout and E_full uses the full training set. The subsets are random (seeded by the
fold), so that on the motion sensor data (windows grouped by subject) they contain windows of all training subjects.
"""
import numpy as np
import torch


def subset_sizes(n):
    """Subset sizes: range(10, n, n // 20), plus the full training set."""
    sizes = list(range(10, n, max(1, n // 20)))
    if not sizes or sizes[-1] != n:
        sizes.append(n)
    return sizes


def subset_order(n, seed):
    """Random order of the training rows; the subset of size s is order[:s] (nested subsets)."""
    return torch.randperm(n, generator=torch.Generator().manual_seed(10_000 + int(seed))).numpy()


def rel_change(E, E0):
    return (torch.linalg.norm(E - E0) / torch.linalg.norm(E0)).item()
