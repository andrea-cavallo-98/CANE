"""
Train and evaluate a VNN (models/models.py) on one view (--view first / second) or on the concatenation of both views
(--view both, covariance of the concatenated views), one hyperparameter configuration per call.

    python training/train_vnn.py --dset adni1 --view both --hidden_sizes 64,64 --hidden_mlp_sizes 64,128 --K 2 \
        --dropout 0.3 --batchSize 2000 --out_name runs/my_vnn

Same protocol, training loop and output as train_cane.py.
"""
import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import json
import time
import numpy as np
import torch
from torch import nn, optim
from copy import deepcopy
from sklearn.utils.class_weight import compute_class_weight
from models.models import VNN
from utils.utils import parse_args, output_path, normalize_cov, sample_cov, compute_multiclass_accuracy
from utils.stability import subset_sizes, subset_order, rel_change
import data_folder.data_loading as data_loading

device = "cuda" if torch.cuda.is_available() else "cpu"
args = parse_args()
out_name = output_path(args, f"vnn_{args.dset}_{args.view}")
VIEW_COV = {"first": "view1", "second": "view2", "both": "both"}   # key of the raw-signal covariance (motion data)


def select_view(X, view):
    return {"first": lambda: X[0], "second": lambda: X[1], "both": lambda: torch.cat(X, dim=1)}[view]()


def evaluate(NN, X, y, C, task):
    """Metric to maximize: accuracy (classification) or -MAE (regression)."""
    yHat = NN(X, C)
    if task == "classification":
        return compute_multiclass_accuracy(yHat.squeeze(), y).item()
    return -nn.L1Loss()(yHat.squeeze(), y.squeeze()).item()


all_val, all_test, all_epochs = [], [], []
all_stab = dict(sizes=[], test=[], rel_emb=[])
t_start = time.time()
print("DATASET:", args.dset, "VIEW:", args.view, "device:", device)

for it in range(args.first_seed, args.first_seed + args.iterations):
    Xtrain, ytrain, Xval, yval, Xtest, ytest, F_out, task, metric, cv_info = data_loading.load_data(args.dset, it, args.cv_folds)
    Xtrain, Xval, Xtest = [select_view(X, args.view).to(device) for X in (Xtrain, Xval, Xtest)]
    ytrain, yval, ytest = ytrain.to(device), yval.to(device), ytest.to(device)

    raw = data_loading.LAST_COVS is not None and args.cov_source == "raw"
    if raw:
        C = normalize_cov(data_loading.LAST_COVS[VIEW_COV[args.view]].to(device), args.cov_norm)
    else:
        C = normalize_cov(sample_cov(Xtrain), args.cov_norm)

    torch.manual_seed(it)
    NN = VNN(input_size=Xtrain.shape[2], output_size=F_out, hidden_sizes=args.hidden_sizes,
             hidden_mlp_sizes=args.hidden_mlp_sizes, K=args.K, bias=True, dropout=args.dropout,
             node_readout=args.node_readout, device=device, use_batch_norms=args.use_batch_norm,
             use_layer_norms=args.use_layer_norm, task=task, N=C.shape[0], ln_type=args.ln_type).to(device)
    n_params = sum(p.numel() for p in NN.parameters())

    if task == "regression":
        Loss = nn.MSELoss()
    else:
        classes = np.array(torch.unique(ytrain.cpu().flatten()))
        class_weights = torch.FloatTensor(compute_class_weight(
            class_weight="balanced", classes=classes, y=ytrain.cpu().flatten().numpy())).to(device)
        Loss = nn.NLLLoss(weight=class_weights)
    optimizer = optim.Adam(NN.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val, Best_NN = -np.inf, deepcopy(NN)
    last_patience_acc, patience_counter, epochs_run = -np.inf, 0, 0
    nTrainBatches = int(np.ceil(Xtrain.shape[0] / args.batchSize))
    for epoch in range(args.nEpochs):
        train_perm_idx = torch.randperm(Xtrain.shape[0], device=device)
        for batch in range(nTrainBatches):
            idx = train_perm_idx[batch * args.batchSize:(batch + 1) * args.batchSize]
            NN.train()
            NN.zero_grad()
            Loss(NN(Xtrain[idx], C).squeeze(), ytrain[idx].squeeze()).backward()
            optimizer.step()

        with torch.no_grad():
            NN.eval()
            accVal = evaluate(NN, Xval, yval, C, task)
            if accVal > best_val:
                best_val, Best_NN = accVal, deepcopy(NN)
            if accVal > last_patience_acc:
                patience_counter, last_patience_acc = 0, accVal
            else:
                patience_counter += 1
        epochs_run = epoch + 1
        if args.patience > 0 and patience_counter > args.patience:
            break

    NN = Best_NN
    with torch.no_grad():
        NN.eval()
        accTest = evaluate(NN, Xtest, ytest, C, task)

        if args.stability:   # finite-sample stability: covariance re-estimated on random training subsets
            E0 = NN(Xtest, C, ret_emb=True)
            n_tr = Xtrain.shape[0]
            order, st_test, st_rel = subset_order(n_tr, it), [], []
            for size in subset_sizes(n_tr):
                rows = order[:size]
                if raw:
                    Cp = normalize_cov(data_loading.raw_covs_subset(args.dset, cv_info, rows)[VIEW_COV[args.view]].to(device), args.cov_norm)
                else:
                    Cp = normalize_cov(sample_cov(Xtrain[torch.as_tensor(rows, device=device)]), args.cov_norm)
                st_test.append(abs(evaluate(NN, Xtest, ytest, Cp, task)))
                st_rel.append(rel_change(NN(Xtest, Cp, ret_emb=True), E0))
            all_stab["sizes"].append(subset_sizes(n_tr)); all_stab["test"].append(st_test); all_stab["rel_emb"].append(st_rel)
            print(f"  stability: sizes {subset_sizes(n_tr)[0]}..{n_tr}, test {st_test[0]:.4f} -> {st_test[-1]:.4f}, "
                  f"relative embedding perturbation {st_rel[0]:.4f} -> {st_rel[-1]:.2e}", flush=True)

    all_val.append(abs(best_val))
    all_test.append(abs(accTest))
    all_epochs.append(epochs_run)
    print(f"  run {it}: val {abs(best_val):.4f}  test {abs(accTest):.4f}  epochs {epochs_run}  "
          f"({time.time() - t_start:.0f}s)", flush=True)

results = dict(model="vnn", dset=args.dset, view=args.view, task=task, metric=metric, n_params=n_params,
               val=all_val, test=all_test, epochs=all_epochs, time_s=time.time() - t_start, args=vars(args))
if args.stability:
    results["stability"] = all_stab
os.makedirs(os.path.dirname(out_name) or ".", exist_ok=True)
with open(out_name + ".json", "w") as f:
    json.dump(results, f, indent=1)
print(f"\nVNN {args.dset} ({args.view}): test {np.mean(all_test):.4f} +- {np.std(all_test):.4f}  "
      f"(val {np.mean(all_val):.4f})  params {n_params}  -> {out_name}.json")
