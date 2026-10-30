"""
Train and evaluate TOCCA (models/tocca.py) with a joint MLP readout on the two views of a dataset, one configuration
per call.

    python training/train_tocca.py --dset adni1 --tocca_type w --tocca_layers 2 --tocca_width 200 --tocca_shared 10 \
        --tocca_l2dist 1e-3 --weight_decay 1e-4 --lr 1e-2 --batchSize 2000 --dropout 0.3 --out_name runs/my_tocca

Follows the official run_tocca.py (https://github.com/hdcouture/TOCCA, function train_test_model). Changes, marked
"# CHANGE:" below:
  A. Joint readout (TOCCA paper, multi-view prediction; not in the released code, models/tocca.py change 6): an MLP
     with one hidden layer of 128 units on the concatenated shared representations [B_1, B_2] of the two views,
     trained end to end with TOCCA; its task loss replaces the per-view task losses (loss = readout task loss +
     l2dist weight * ||B_1 - B_2||^2 + L2 penalty) and its output is the prediction.
  B. Epochs and checkpoint: at most --nEpochs epochs; the checkpoint (weights and batch-norm / whitening statistics)
     with the lowest validation task loss is evaluated, early stopping after --patience epochs without improvement,
     as for all our models (the original trains a fixed number of epochs and evaluates the last one). Training also
     stops if a step fails or the loss becomes non-finite (the best checkpoint so far is kept).
  C. Regression (new): label = target standardized on the training samples, MSE task loss, MAE on the original scale.
  D. A last mini-batch with fewer than 2 samples is skipped (batch statistics undefined).
  E. Two views flattened (brain: N features, motion sensor data: N x F window statistics), our data loading,
     cross-validation folds, seeds and JSON output.
Kept from the original: per-view z-scoring with the training mean and std (+1e-6), one-hot labels, the Nadam optimizer
(Keras defaults), mini-batches reshuffled every epoch, the loss of the compiled Keras model (models/tocca.py).
"""
import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import json
import time
import random
import traceback
import numpy as np
import torch
from utils.utils import parse_args, output_path
import data_folder.data_loading as data_loading
from models.tocca import TOCCA

device = "cuda" if torch.cuda.is_available() else "cpu"
args = parse_args()
cfg_name = (f"tocca_{args.dset}_{args.tocca_type}_L{args.tocca_layers}_w{args.tocca_width}_s{args.tocca_shared}"
            f"_lam{args.tocca_l2dist:g}_l2{args.weight_decay:g}_lr{args.lr:g}_b{args.batchSize}_do{args.dropout:g}")
out_name = output_path(args, cfg_name)


def set_seed(random_seed):
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)


flat = lambda X: X.reshape(X.shape[0], -1).float().to(device)   # CHANGE (E): (T, N, F) -> (T, N*F)

all_val, all_test, all_epochs, all_best, error, task, metric, n_params = [], [], [], [], None, None, None, 0
t0 = time.time()
print(f"TOCCA-{args.tocca_type.upper()} {args.dset} layers={args.tocca_layers} width={args.tocca_width} "
      f"shared={args.tocca_shared} l2dist={args.tocca_l2dist:g} l2={args.weight_decay:g} lr={args.lr:g} "
      f"batch={args.batchSize} dropout={args.dropout:g}")
try:
    for it in range(args.first_seed, args.first_seed + args.iterations):
        set_seed(it)
        Xtr, ytr, Xva, yva, Xte, yte, F_out, task, metric, _ = data_loading.load_data(args.dset, it, args.cv_folds)   # CHANGE (E)
        X_train, X_val, X_test = [[flat(X[v]) for v in range(2)] for X in (Xtr, Xva, Xte)]

        # normalize (original)
        mean = [X.mean(dim=0) for X in X_train]
        std = [X.std(dim=0, unbiased=False) + 1e-6 for X in X_train]
        X_train = [(X - m) / s for X, m, s in zip(X_train, mean, std)]
        X_val = [(X - m) / s for X, m, s in zip(X_val, mean, std)]
        X_test = [(X - m) / s for X, m, s in zip(X_test, mean, std)]

        if task == "classification":
            # one-hot labels (original: label_binarize)
            nclasses = F_out
            onehot = lambda y: torch.nn.functional.one_hot(y.long().reshape(-1), nclasses).float().to(device)
            out_train, out_val = onehot(ytr), onehot(yva)
        else:
            # CHANGE (C): standardized target (n x 1)
            nclasses = 1
            y_mean, y_std = ytr.float().mean(), ytr.float().std()
            out_train, out_val = [((y.float().reshape(-1, 1) - y_mean) / y_std).to(device) for y in (ytr, yva)]

        input_dims = [X.shape[1] for X in X_train]
        model = TOCCA(args.tocca_type, nclasses, input_dims, args.tocca_layers, args.tocca_width, args.tocca_shared,
                      l2dist_weight=args.tocca_l2dist, momentum=args.tocca_momentum, l2_weight=args.weight_decay,
                      sd_weight=args.tocca_sd, zca_r=args.tocca_zca, dropout=args.dropout, task=task,
                      readout="mlp", readout_input="shared", readout_loss="replace").to(device)   # CHANGE (A)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.NAdam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-7, momentum_decay=4e-3)

        n = X_train[0].shape[0]
        best_val_loss, best_state, best_epoch, bad_epochs, epochs_run = np.inf, None, 0, 0, 0
        for epoch in range(args.nEpochs):
            epochs_run = epoch + 1
            model.train()
            perm = torch.randperm(n, device=device)                      # orig: model.fit(..., shuffle=True)
            failed = False
            for start in range(0, n, args.batchSize):
                idx = perm[start:start + args.batchSize]
                if len(idx) < 2:                                         # CHANGE (D)
                    continue
                try:
                    shared, outputs, y_ro = model(*[X[idx] for X in X_train])
                    loss = model.loss(shared, outputs, out_train[idx], y_ro)
                    if not torch.isfinite(loss):
                        failed = True
                        break
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                except RuntimeError as e:                                # CHANGE (B): e.g. eigh failure
                    print(f"  epoch {epoch}: training step failed ({e}); keeping the best checkpoint", flush=True)
                    failed = True
                    break
            if failed:
                break

            # CHANGE (B): validation task loss of the readout, best checkpoint, early stopping
            with torch.no_grad():
                model.eval()
                _, _, y_ro = model(*X_val)
                val_loss = model.task_loss(y_ro, out_val).item()
            if np.isfinite(val_loss) and val_loss < best_val_loss:
                best_val_loss, best_epoch, bad_epochs = val_loss, epoch + 1, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    break

        if best_state is None:
            raise RuntimeError("training failed before the first validation checkpoint")
        model.load_state_dict(best_state)

        with torch.no_grad():
            model.eval()
            res = []
            for xs, yraw in ((X_val, yva), (X_test, yte)):
                _, _, y_ro = model(*xs)
                if task == "classification":
                    res.append((y_ro.argmax(1).cpu() == yraw.long().reshape(-1)).float().mean().item())
                else:   # CHANGE (C): MAE on the original scale
                    pred = y_ro.reshape(-1).cpu() * y_std + y_mean
                    res.append((pred - yraw.float().reshape(-1)).abs().mean().item())
        all_val.append(res[0]); all_test.append(res[1]); all_epochs.append(epochs_run); all_best.append(best_epoch)
        print(f"  run {it}: val {res[0]:.4f}  test {res[1]:.4f}  epochs {epochs_run} (best {best_epoch})  "
              f"({time.time() - t0:.0f}s)", flush=True)
except Exception as e:
    error = f"{type(e).__name__}: {e}"
    traceback.print_exc()

task = task or ("classification" if args.dset in data_loading.HAR else "regression")
metric = metric or ("acc" if task == "classification" else "mae")
res = dict(model="tocca", dset=args.dset, view="both", task=task, metric=metric, n_params=n_params,
           n_components=args.tocca_shared, tocca_type=args.tocca_type, val=all_val, test=all_test, epochs=all_epochs,
           best_epoch=all_best, time_s=time.time() - t0, error=error, args=vars(args))
os.makedirs(os.path.dirname(out_name) or ".", exist_ok=True)
with open(out_name + ".json", "w") as f:
    json.dump(res, f, indent=1)
print(f"TOCCA {args.dset}: " + (f"test {np.mean(all_test):.4f} +- {np.std(all_test):.4f}" if not error else f"ERROR {error}")
      + f" -> {out_name}.json")
