"""
Data loading for the 7 datasets of the paper (files created by the preparation scripts in data_folder/, see README).

Brain data (regression of the age, MAE): adni1, adni2, adni3, abide
    files <DATA_ROOT>/<folder>/<name>_X1.npy (view 1, cortical thickness), <name>_X2.npy (view 2, volumes),
    <name>_y.npy (age); every feature is standardized over all patients, one node feature per brain region.
    Fixed split (seed 0): 60% train, 20% validation, 20% test. Cross-validation: the training and validation patients
    are pooled and split into 4 random folds (seed 0); the test patients are fixed.
Motion sensor data (activity classification, accuracy): mhealth_loc_stats, realdisp_loc_stats, dsads_loc_stats
    file <DATA_ROOT>/<folder>/<folder>_loc_cv_data: per window, 5 statistics per channel (mean, std, min, max, mean
    absolute difference), label, subject, and per subject the sums of the raw signals needed for the in-view
    covariances. Cross-validation over the training + validation subjects (fold k validates subjects
    sorted(subjects)[k::4]), fixed test subjects. Every split is standardized with its own statistics; the in-view
    covariances are the correlation matrices of the raw signals of the fold's training windows (load_cv_fold sets
    LAST_COVS). <folder>_loc_window_sums holds per-window raw sums for the stability experiments (raw_covs_subset).

DATA_ROOT is data_folder/datasets, or the folder given by the environment variable CANE_DATA_DIR.
"""
import os
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_ROOT = os.environ.get("CANE_DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets"))
BRAIN = {"adni1": "adni", "adni2": "adni", "adni3": "adni", "abide": "abide"}
HAR = {"mhealth_loc_stats": "mhealth", "realdisp_loc_stats": "realdisp", "dsads_loc_stats": "dsads"}
DATASETS = list(BRAIN) + list(HAR)

LAST_COVS = None   # motion sensor data: in-view covariances of the raw signals of the current training split


def path(*parts):
    return os.path.join(DATA_ROOT, *parts)


def _load_torch(f):
    return torch.load(f, weights_only=False)


def load_dataset(name, seed=0):
    """
    Brain datasets, fixed random split (60 / 20 / 20) with seed `seed`.
    Returns Xtrain, ytrain, Xval, yval, Xtest, ytest, F_out, task, metric; X* are lists of the two views (T, N_i, 1).
    """
    if name not in BRAIN:
        raise NotImplementedError(f"Dataset {name} not available (motion sensor data: use load_cv_fold)")
    X1 = np.load(path(BRAIN[name], f"{name}_X1.npy"))
    X2 = np.load(path(BRAIN[name], f"{name}_X2.npy"))
    y = torch.FloatTensor(np.load(path(BRAIN[name], f"{name}_y.npy")))
    X1 = torch.FloatTensor(StandardScaler().fit_transform(X1)).unsqueeze(-1)
    X2 = torch.FloatTensor(StandardScaler().fit_transform(X2)).unsqueeze(-1)
    X1train, X1val, X2train, X2val, ytrain, yval = train_test_split(X1, X2, y, test_size=0.4, random_state=seed)
    X1val, X1test, X2val, X2test, yval, ytest = train_test_split(X1val, X2val, yval, test_size=0.5, random_state=seed)
    return [X1train, X2train], ytrain, [X1val, X2val], yval, [X1test, X2test], ytest, 1, "regression", "mae"


def _split_features(W, mask, views, n_acc):
    """Standardized window statistics of a split (standardized with the split's own statistics)."""
    S = W["stats"][mask]
    S = (S - S.mean(dim=0, keepdim=True)) / (S.std(dim=0, keepdim=True) + 1e-8)
    idx = [list(ia) + [n_acc + j for j in ig] for ia, ig in views]
    return [S[:, i] for i in idx], idx


def _correlation(sums, subjects, idx):
    """Correlation matrix of the raw signals of the given subjects (channels idx)."""
    n = sum(sums[s]["n"] for s in subjects)
    mu = sum(sums[s]["s"] for s in subjects) / n
    C = sum(sums[s]["ss"] for s in subjects) / n - torch.outer(mu, mu)
    C = C[idx][:, idx]
    d = torch.sqrt(torch.diagonal(C))
    return (C / (d[:, None] * d[None, :])).float()


def load_cv_fold(name, fold, n_folds, original_split=False):
    """
    Fold `fold` of the n_folds-fold cross-validation (test set fixed).
    Returns Xtrain, ytrain, Xval, yval, Xtest, ytest, F_out, task, metric, info. For the motion sensor data it sets
    LAST_COVS (in-view covariances of the fold's training windows) and info contains the pooled indices of the
    training windows and the channel indices of the views (for raw_covs_subset). original_split=True: the fixed
    train / validation subjects of the original split instead of a fold.
    """
    global LAST_COVS
    LAST_COVS = None
    if name in BRAIN:
        Xtr0, ytr0, Xva0, yva0, Xte0, yte0, F_out, task, metric = load_dataset(name, seed=0)
        Xp = [torch.cat([a, b], dim=0) for a, b in zip(Xtr0, Xva0)]
        yp = torch.cat([ytr0, yva0], dim=0)
        perm = np.random.RandomState(0).permutation(len(yp))
        is_val = torch.zeros(len(yp), dtype=torch.bool)
        is_val[torch.from_numpy(np.sort(perm[fold::n_folds]))] = True
        return ([x[~is_val] for x in Xp], yp[~is_val], [x[is_val] for x in Xp], yp[is_val], Xte0, yte0, F_out, task,
                metric, dict(train_subjects=int((~is_val).sum()), val_subjects=int(is_val.sum())))
    if name not in HAR:
        raise NotImplementedError(f"Dataset {name} not available")

    d = _load_torch(path(HAR[name], f"{HAR[name]}_loc_cv_data"))
    views, n_acc = d["views"], d["n_acc"]
    tr, va, te = d["windows"]["train"], d["windows"]["val"], d["windows"]["test"]
    pooled = {k: torch.cat([tr[k], va[k]], dim=0) for k in ("stats", "y", "subj")}
    sums = {**tr["sums"], **va["sums"]}
    subjects = sorted(sums)
    val_subj = list(d["splits"]["val"]) if original_split else subjects[fold::n_folds]
    train_subj = [s for s in subjects if s not in val_subj]
    is_val = torch.from_numpy(np.isin(pooled["subj"].numpy(), val_subj))
    Xtr, idx = _split_features(pooled, ~is_val, views, n_acc)
    Xva, _ = _split_features(pooled, is_val, views, n_acc)
    Xte, _ = _split_features(te, torch.ones(len(te["y"]), dtype=torch.bool), views, n_acc)
    LAST_COVS = dict(view1=_correlation(sums, train_subj, idx[0]), view2=_correlation(sums, train_subj, idx[1]),
                     both=_correlation(sums, train_subj, idx[0] + idx[1]))
    F_out = int(pooled["y"].max()) + 1
    return (Xtr, pooled["y"][~is_val], Xva, pooled["y"][is_val], Xte, te["y"], F_out, "classification", "acc",
            dict(train_subjects=train_subj, val_subjects=val_subj, train_rows=np.where(~is_val.numpy())[0], view_idx=idx))


def load_data(name, it, cv_folds):
    """Data of run `it`: fold it % cv_folds if cv_folds > 0, else the fixed split (brain data: seed it)."""
    if cv_folds > 0:
        return load_cv_fold(name, it % cv_folds, cv_folds)
    if name in HAR:
        return load_cv_fold(name, 0, 1, original_split=True)
    global LAST_COVS
    LAST_COVS = None
    return load_dataset(name, seed=it) + (None,)


_WINDOW_SUMS_CACHE = {}


def raw_covs_subset(name, info, rows):
    """
    In-view raw-signal correlations (same keys and estimator as LAST_COVS) of a subset of a fold's training windows:
    rows indexes the fold's training windows (0 .. n_train - 1, the order of Xtrain), info is the dict returned by
    load_cv_fold. Uses the per-window sums of data_folder/make_window_sums.py.
    """
    if name not in _WINDOW_SUMS_CACHE:
        _WINDOW_SUMS_CACHE[name] = _load_torch(path(HAR[name], f"{HAR[name]}_loc_window_sums"))
    ws = _WINDOW_SUMS_CACHE[name]
    pooled_rows = torch.as_tensor(np.asarray(info["train_rows"])[np.asarray(rows)])
    n = len(pooled_rows) * ws["L"]
    mu = ws["s"][pooled_rows].sum(dim=0) / n
    C = ws["ss"][pooled_rows].double().sum(dim=0) / n - torch.outer(mu, mu)

    def corr(idx):
        Ci = C[idx][:, idx]
        d = torch.sqrt(torch.diagonal(Ci))
        return (Ci / (d[:, None] * d[None, :])).float()
    idx = info["view_idx"]
    return dict(view1=corr(idx[0]), view2=corr(idx[1]), both=corr(idx[0] + idx[1]))
