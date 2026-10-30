"""Command-line arguments shared by the training scripts, covariance helpers and metrics."""
import argparse
import os
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def parse_boolean(value):
    return value.lower() in ["true", "yes", "y", "1", "t"]


def parse_sizes(value):
    """'32,16' -> [32, 16]"""
    return [int(x) for x in value.split(",")]


def parse_args():
    """Arguments of the training scripts in training/. Defaults are the settings used in the paper."""
    p = argparse.ArgumentParser()
    # data and protocol
    p.add_argument("--dset", type=str, required=True,
                   help="adni1, adni2, adni3, abide, mhealth_loc_stats, realdisp_loc_stats or dsads_loc_stats")
    p.add_argument("--cv_folds", type=int, default=4,
                   help="K-fold cross-validation over the pooled training + validation data (test set fixed); "
                        "run `it` uses fold it %% cv_folds. 0: the fixed train / val / test split")
    p.add_argument("--iterations", type=int, default=4, help="number of runs (folds), seeds first_seed, first_seed + 1, ...")
    p.add_argument("--first_seed", type=int, default=0)
    p.add_argument("--out_name", type=str, default=None, help="result file path without the .json extension")
    p.add_argument("--out_dir", type=str, default=os.path.join(REPO, "runs"), help="result folder if --out_name is not given")
    p.add_argument("--stability", type=parse_boolean, default=False,
                   help="after training, run the finite-sample stability protocol (utils/stability.py)")
    # optimization (CANE, VNN, TOCCA, SDGCCA)
    p.add_argument("--nEpochs", type=int, default=1000)
    p.add_argument("--patience", type=int, default=100, help="early stopping patience in epochs (0: off)")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=1e-5, help="Adam weight decay (L2 weight for TOCCA and SDGCCA)")
    p.add_argument("--batchSize", type=int, default=100_000_000, help="mini-batch size (default: full batch)")
    p.add_argument("--dropout", type=float, default=0.0)
    # CANE / VNN architecture
    p.add_argument("--hidden_vnn_sizes", type=parse_sizes, default=[32], help="CANE: sizes of the L_v in-view layers")
    p.add_argument("--hidden_sizes", type=parse_sizes, default=[32, 32],
                   help="CANE: [in-view output size] + sizes of the L_c cross-view layers; VNN: sizes of the L layers")
    p.add_argument("--hidden_mlp_sizes", type=parse_sizes, default=[32, 128],
                   help="[F, h_1, ...]: F = embedding size per node, h_l = hidden sizes of the readout MLP "
                        "(baselines: hidden sizes of the sklearn MLP readout)")
    p.add_argument("--K", type=int, default=2, help="filter order")
    p.add_argument("--node_readout", type=str, default="cat", help="cat (concatenate the node embeddings) or mean")
    p.add_argument("--use_batch_norm", type=parse_boolean, default=False)
    p.add_argument("--use_layer_norm", type=parse_boolean, default=False,
                   help="per-sample layer normalization in the nonlinear covariance-filter layers")
    p.add_argument("--ln_type", type=str, default="graph", help="graph (over nodes and features of each sample) or node")
    p.add_argument("--cov_norm", type=str, default="trace", help="normalization of the covariance matrices: trace or none")
    p.add_argument("--cov_source", type=str, default="raw",
                   help="motion sensor data: in-view covariances from the raw signals (raw) or from the node features")
    p.add_argument("--ablation_type", type=str, default=None, help="CANE ablations: in_view or cross_view")
    p.add_argument("--view", type=str, default="both", help="VNN and baselines: first, second or both views")
    # baselines (training/train_baselines.py)
    p.add_argument("--method", type=str, default="mlp", help="mlp, pca, spca, cca, rcca, pls, kcca or dcca")
    p.add_argument("--n_components", type=int, default=10, help="number of components (baselines, SDGCCA)")
    # SDGCCA
    p.add_argument("--sdgcca_emb", type=str, default="256,64,16", help="layer sizes of each view's network")
    p.add_argument("--sdgcca_patience", type=int, default=30, help="early stopping patience on the validation loss")
    # TOCCA
    p.add_argument("--tocca_type", type=str, default="w", help="w (ZCA whitening), sd (soft decorrelation) or nd (none)")
    p.add_argument("--tocca_layers", type=int, default=2, help="hidden layers per view")
    p.add_argument("--tocca_width", type=int, default=200, help="hidden layer size")
    p.add_argument("--tocca_shared", type=int, default=10, help="size of the shared (CCA) representation")
    p.add_argument("--tocca_l2dist", type=float, default=1.0, help="weight of the CCA (l2 distance) loss")
    p.add_argument("--tocca_momentum", type=float, default=0.99, help="batch-norm momentum (Keras convention)")
    p.add_argument("--tocca_sd", type=float, default=0.0, help="soft-decorrelation weight (variant sd)")
    p.add_argument("--tocca_zca", type=float, default=1e-4, help="ZCA regularization (variant w)")
    return p.parse_args()


def output_path(args, name):
    """Result file path without extension: --out_name, or <out_dir>/<name>."""
    return args.out_name if args.out_name else os.path.join(args.out_dir, name)


def normalize_cov(C, how="trace"):
    """Normalize a (cross-)covariance matrix by its trace (how='trace') or not at all (how='none')."""
    if how == "trace":
        return C / torch.trace(C)
    if how == "none":
        return C
    raise NotImplementedError(f"Covariance normalization {how} not available")


def sample_cov(X):
    """Sample covariance of X with shape (T, N, F_in): the F_in node features are treated as extra samples."""
    if X.shape[2] > 1:
        X = X.permute((0, 2, 1)).reshape(-1, X.shape[1])
    return torch.cov(X.squeeze(-1).T)


def compute_multiclass_accuracy(output, target):
    preds = output.argmax(1).type_as(target)
    return preds.eq(target).double().sum() / len(target)
