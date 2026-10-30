"""
Train and evaluate a CANE (models/models.py, class CCANN) on one dataset, one hyperparameter configuration per call.

    python training/train_cane.py --dset adni1 --hidden_vnn_sizes 64 --hidden_sizes 64,64 --hidden_mlp_sizes 64,128 --K 1 \
        --dropout 0.3 --batchSize 2000 --out_name runs/my_cane

With the default --cv_folds 4 --iterations 4, run it = 0, ..., 3 trains on fold it (seed it) and evaluates on the
fixed test set. Training: Adam, at most --nEpochs epochs, the checkpoint with the best validation metric is kept,
early stopping after --patience epochs without improvement. The cross-view matrices are computed from the in-view
outputs of the full training set, during training and for validation / test.
Output: <out_name>.json with the validation and test metric of every run (MAE for regression, accuracy for
classification), the number of trainable parameters, the epochs run and, with --stability True, the results of the
finite-sample stability protocol (utils/stability.py).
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
from models.models import CCANN
from utils.utils import parse_args, output_path, normalize_cov, sample_cov, compute_multiclass_accuracy
from utils.stability import subset_sizes, subset_order, rel_change
import data_folder.data_loading as data_loading

device = "cuda" if torch.cuda.is_available() else "cpu"
args = parse_args()
out_name = output_path(args, f"cane_{args.dset}")


def evaluate(NN, X, y, C_cov, C_cross, task):
    """Metric to maximize: accuracy (classification) or -MAE (regression)."""
    yHat, _ = NN(X, C_cov, C_cross)
    if task == "classification":
        return compute_multiclass_accuracy(yHat.squeeze(), y).item()
    return -nn.L1Loss()(yHat.squeeze(), y.squeeze()).item()


all_val, all_test, all_epochs = [], [], []
all_stab = dict(sizes=[], test=[], rel_emb=[])
t_start = time.time()
print("DATASET:", args.dset, "device:", device)

for it in range(args.first_seed, args.first_seed + args.iterations):
    Xtrain, ytrain, Xval, yval, Xtest, ytest, F_out, task, metric, cv_info = data_loading.load_data(args.dset, it, args.cv_folds)
    Xtrain, Xval, Xtest = [[x.to(device) for x in X] for X in (Xtrain, Xval, Xtest)]
    ytrain, yval, ytest = ytrain.to(device), yval.to(device), ytest.to(device)

    raw = data_loading.LAST_COVS is not None and args.cov_source == "raw"
    if raw:    # motion sensor data: in-view covariances of the raw signals of the training windows
        C_cov = [normalize_cov(data_loading.LAST_COVS[k].to(device), args.cov_norm) for k in ("view1", "view2")]
    else:      # covariances of the node features
        C_cov = [normalize_cov(sample_cov(x), args.cov_norm) for x in Xtrain]

    torch.manual_seed(it)
    NN = CCANN(input_size=Xtrain[0].shape[2], output_size=F_out, hidden_sizes=args.hidden_sizes,
               hidden_mlp_sizes=args.hidden_mlp_sizes, hidden_vnn_sizes=args.hidden_vnn_sizes, K=args.K, bias=True,
               dropout=args.dropout, node_readout=args.node_readout, device=device,
               use_batch_norms=args.use_batch_norm, use_layer_norms=args.use_layer_norm, task=task,
               N1=C_cov[0].shape[0], N2=C_cov[1].shape[0], ablation_type=args.ablation_type,
               cross_norm=args.cov_norm, ln_type=args.ln_type).to(device)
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
    nTrainBatches = int(np.ceil(Xtrain[0].shape[0] / args.batchSize))
    for epoch in range(args.nEpochs):
        train_perm_idx = torch.randperm(Xtrain[0].shape[0], device=device)
        for batch in range(nTrainBatches):
            idx = train_perm_idx[batch * args.batchSize:(batch + 1) * args.batchSize]
            NN.train()
            NN.zero_grad()
            yHatTrain, _ = NN([x[idx] for x in Xtrain], C_cov, X_full=Xtrain)   # A12 from the full training set
            Loss(yHatTrain.squeeze(), ytrain[idx].squeeze()).backward()
            optimizer.step()

        with torch.no_grad():
            NN.eval()
            accVal = evaluate(NN, Xval, yval, C_cov, NN.compute_cross(Xtrain, C_cov), task)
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
        C_eval = NN.compute_cross(Xtrain, C_cov)
        accTest = evaluate(NN, Xtest, ytest, C_cov, C_eval, task)

        if args.stability:   # finite-sample stability: covariances re-estimated on random training subsets
            E0 = NN(Xtest, C_cov, C_eval, ret_emb=True)
            n_tr = Xtrain[0].shape[0]
            order, st_test, st_rel = subset_order(n_tr, it), [], []
            for size in subset_sizes(n_tr):
                rows = order[:size]
                Xsub = [x[torch.as_tensor(rows, device=device)] for x in Xtrain]
                if raw:
                    covs = data_loading.raw_covs_subset(args.dset, cv_info, rows)
                    Cp = [normalize_cov(covs[k].to(device), args.cov_norm) for k in ("view1", "view2")]
                else:
                    Cp = [normalize_cov(sample_cov(x), args.cov_norm) for x in Xsub]
                Cc = NN.compute_cross(Xsub, Cp)
                st_test.append(abs(evaluate(NN, Xtest, ytest, Cp, Cc, task)))
                st_rel.append(rel_change(NN(Xtest, Cp, Cc, ret_emb=True), E0))
            all_stab["sizes"].append(subset_sizes(n_tr)); all_stab["test"].append(st_test); all_stab["rel_emb"].append(st_rel)
            print(f"  stability: sizes {subset_sizes(n_tr)[0]}..{n_tr}, test {st_test[0]:.4f} -> {st_test[-1]:.4f}, "
                  f"relative embedding perturbation {st_rel[0]:.4f} -> {st_rel[-1]:.2e}", flush=True)

    all_val.append(abs(best_val))
    all_test.append(abs(accTest))
    all_epochs.append(epochs_run)
    print(f"  run {it}: val {abs(best_val):.4f}  test {abs(accTest):.4f}  epochs {epochs_run}  "
          f"({time.time() - t_start:.0f}s)", flush=True)

results = dict(model="cane", dset=args.dset, view="both", task=task, metric=metric, n_params=n_params,
               val=all_val, test=all_test, epochs=all_epochs, ablation_type=args.ablation_type,
               time_s=time.time() - t_start, args=vars(args))
if args.stability:
    results["stability"] = all_stab
os.makedirs(os.path.dirname(out_name) or ".", exist_ok=True)
with open(out_name + ".json", "w") as f:
    json.dump(results, f, indent=1)
print(f"\nCANE {args.dset}: test {np.mean(all_test):.4f} +- {np.std(all_test):.4f}  "
      f"(val {np.mean(all_val):.4f})  params {n_params}  -> {out_name}.json")
