"""
Baselines with an MLP readout, one method and one configuration per call.

    python training/train_baselines.py --dset adni1 --method cca --view both --n_components 10 --hidden_mlp_sizes 128,128 \
        --out_name runs/my_cca

Methods:
    mlp                 MLP on the input features                                  --view first / second / both
    pca, spca           (sparse) PCA to n_components, then MLP                     --view first / second / both
    cca, rcca, pls,     two-view projections to n_components per view, then MLP     both views
    kcca, dcca          on the concatenated projections
Each view is a T x (N F) matrix (the node features of the motion sensor data are flattened). PCA, CCA and PLS are the
scikit-learn implementations, sparse PCA is scikit-learn's MiniBatchSparsePCA (alpha 0.1); RCCA (Ledoit-Wolf
regularization), KCCA (RBF kernel) and DCCA (networks with one hidden layer of 128 units) are adapted from mvlearn
(models/). The readout is scikit-learn's MLPClassifier / MLPRegressor with hidden layers --hidden_mlp_sizes,
max_iter=500, seeded with the run index. With --stability True (two-view methods), the projections are refitted on
random training subsets while the readout is kept fixed (utils/stability.py).
"""
import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import json
import time
import traceback
import numpy as np
import torch
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.decomposition import PCA, MiniBatchSparsePCA
from sklearn.cross_decomposition import CCA, PLSCanonical
from utils.utils import parse_args, output_path
from utils.stability import subset_sizes, subset_order
import data_folder.data_loading as data_loading

args = parse_args()
METHOD, VIEW, K = args.method, args.view, args.n_components
hidden = tuple(args.hidden_mlp_sizes)
TWO_VIEW = ["cca", "rcca", "pls", "kcca", "dcca"]
if METHOD in TWO_VIEW and VIEW != "both":
    raise ValueError(f"{METHOD} needs both views")
out_name = output_path(args, f"{METHOD}_{args.dset}_{VIEW}_k{K}_h{'-'.join(map(str, hidden))}")


def flat(X):
    """(T, N, F) -> (T, N F)"""
    X = X.numpy()
    return X.reshape(X.shape[0], -1)


def select(X, view):
    return {"first": X[0], "second": X[1], "both": torch.cat(X, dim=1)}[view]


def make_two_view(method, K, n1, n2):
    if method == "cca":
        return CCA(n_components=K)
    if method == "pls":
        return PLSCanonical(n_components=K)
    if method == "rcca":
        from models.reg_cca import MCCA
        return MCCA(n_components=K, regs="lw")
    if method == "kcca":
        from models.kcca import KMCCA
        return KMCCA(n_components=K, kernel="rbf")
    if method == "dcca":
        from models.dcca import DCCA
        return DCCA(n_components=K, input_size1=n1, input_size2=n2, layer_sizes1=[128, K], layer_sizes2=[128, K])
    raise ValueError(method)


def two_view_features(method, model, Xs, fit):
    A, B = flat(Xs[0]), flat(Xs[1])
    if method in ("cca", "pls"):
        Z1, Z2 = model.fit_transform(A, B) if fit else model.transform(A, B)
    else:
        Z1, Z2 = model.fit_transform([A, B]) if fit else model.transform([A, B])
    return np.concatenate([np.asarray(Z1), np.asarray(Z2)], axis=1)


def features(Xtr, Xva, Xte):
    if METHOD == "mlp":
        return [flat(select(X, VIEW)) for X in (Xtr, Xva, Xte)]
    if METHOD in ("pca", "spca"):
        pr = PCA(n_components=K) if METHOD == "pca" else MiniBatchSparsePCA(n_components=K, alpha=0.1)
        tr, va, te = select(Xtr, VIEW), select(Xva, VIEW), select(Xte, VIEW)
        return pr.fit_transform(flat(tr)), pr.transform(flat(va)), pr.transform(flat(te))
    model = make_two_view(METHOD, K, flat(Xtr[0]).shape[1], flat(Xtr[1]).shape[1])
    Ztr = two_view_features(METHOD, model, Xtr, fit=True)
    return Ztr, two_view_features(METHOD, model, Xva, fit=False), two_view_features(METHOD, model, Xte, fit=False)


all_val, all_test, error, task, metric = [], [], None, None, None
all_stab = dict(sizes=[], test=[], rel_emb=[])
t0 = time.time()
print(f"{METHOD} {args.dset} view={VIEW} K={K} hidden={hidden}")
try:
    for it in range(args.first_seed, args.first_seed + args.iterations):
        torch.manual_seed(it)       # DCCA networks
        np.random.seed(it)          # sparse PCA (MiniBatchSparsePCA uses the global NumPy random state)
        Xtr, ytr, Xva, yva, Xte, yte, F_out, task, metric, _ = data_loading.load_data(args.dset, it, args.cv_folds)
        Ftr, Fva, Fte = features(Xtr, Xva, Xte)
        Model = MLPClassifier if task == "classification" else MLPRegressor
        mlp = Model(hidden_layer_sizes=hidden, max_iter=500, random_state=it).fit(Ftr, ytr.numpy())
        score = accuracy_score if task == "classification" else mean_absolute_error
        all_val.append(float(score(yva.numpy(), mlp.predict(Fva))))
        all_test.append(float(score(yte.numpy(), mlp.predict(Fte))))
        print(f"  run {it}: val {all_val[-1]:.4f}  test {all_test[-1]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if args.stability:   # projections refitted on training subsets, readout MLP fixed
            if METHOD not in TWO_VIEW:
                raise ValueError("--stability is implemented for the two-view projection methods")
            n_tr = Xtr[0].shape[0]
            order, st_test, st_rel = subset_order(n_tr, it), [], []
            for size in subset_sizes(n_tr):
                rows = torch.as_tensor(order[:size])
                try:
                    proj = make_two_view(METHOD, K, flat(Xtr[0]).shape[1], flat(Xtr[1]).shape[1])
                    two_view_features(METHOD, proj, [x[rows] for x in Xtr], fit=True)
                    Fp = two_view_features(METHOD, proj, Xte, fit=False)
                    st_test.append(float(score(yte.numpy(), mlp.predict(Fp))))
                    st_rel.append(float(np.linalg.norm(Fp - Fte) / np.linalg.norm(Fte)))
                except Exception as e:      # e.g. fewer samples than components
                    print(f"    subset {size}: {type(e).__name__}: {e}", flush=True)
                    st_test.append(float("nan")); st_rel.append(float("nan"))
            all_stab["sizes"].append(subset_sizes(n_tr)); all_stab["test"].append(st_test); all_stab["rel_emb"].append(st_rel)
            print(f"  stability: sizes {subset_sizes(n_tr)[0]}..{n_tr}, test {st_test[0]:.4f} -> {st_test[-1]:.4f}, "
                  f"relative embedding perturbation {st_rel[0]:.4f} -> {st_rel[-1]:.2e}", flush=True)
except Exception as e:      # e.g. out of memory (KCCA): recorded in the result file
    error = f"{type(e).__name__}: {e}"
    traceback.print_exc()

task = task or ("classification" if args.dset in data_loading.HAR else "regression")
metric = metric or ("acc" if task == "classification" else "mae")
res = dict(model=METHOD, dset=args.dset, view=VIEW, task=task, metric=metric, n_params=0, n_components=K,
           val=all_val, test=all_test, time_s=time.time() - t0, error=error, args=vars(args))
if args.stability:
    res["stability"] = all_stab
os.makedirs(os.path.dirname(out_name) or ".", exist_ok=True)
with open(out_name + ".json", "w") as f:
    json.dump(res, f, indent=1)
print(f"{METHOD} {args.dset}: " + (f"test {np.mean(all_test):.4f} +- {np.std(all_test):.4f}" if not error else f"ERROR {error}")
      + f" -> {out_name}.json")
