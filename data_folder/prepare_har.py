"""
Motion sensor datasets MHEALTH, REALDISP and DSADS (UCI Machine Learning Repository): two views given by sensor
locations, accelerometer and gyroscope channels (3 axes each), windows of 128 samples with 50% overlap.

    python data_folder/prepare_har.py --dataset mhealth  --raw /path/to/MHEALTHDATASET
    python data_folder/prepare_har.py --dataset realdisp --raw /path/to/realdisp_folder
    python data_folder/prepare_har.py --dataset dsads    --raw /path/to/dsads/data

Raw data:
  MHEALTH   https://archive.ics.uci.edu/dataset/319/mhealth+dataset       files mHealth_subject<1-10>.log
  REALDISP  https://archive.ics.uci.edu/dataset/305/realdisp+activity+recognition+dataset
                                                                          files subject<1-17>_ideal.log
  DSADS     https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities
                                                                          folders a01-a19/p1-p8/s01-s60.txt
Views (channels: accelerometer x, y, z and gyroscope x, y, z of every sensor):
  MHEALTH   view 1: left ankle, view 2: right lower arm (wrist) (6 channels each); 12 activities (null class removed);
            50 Hz; subjects: train 1, 3, 4, 5, 7, 8 / validation 6, 10 / test 2, 9
  REALDISP  view 1: upper body (right and left lower and upper arm, back; 30 channels), view 2: lower body (right and
            left calf and thigh; 24 channels); "ideal" sensor placement; the 10 most frequent activities; 50 Hz;
            subjects: train 1-9 / validation 10-12 / test 13-17
  DSADS     view 1: torso and both arms (18 channels), view 2: both legs (12 channels); 19 activities; 25 Hz; the 60
            segments of 5 s of every (subject, activity) are concatenated into the 5-minute recording before
            windowing; subjects: train 1-4 / validation 5-6 / test 7-8
MHEALTH and REALDISP: the label-filtered logs of the subjects of a split are concatenated and cut into windows starting
every 64 samples; the label of a window is its most frequent label and its subject the subject of its middle sample.
Cross-validation (data_loading.load_cv_fold) pools the training and validation subjects; the test subjects are fixed.

Output, in <DATA_ROOT>/<dataset>/ (see data_folder/data_loading.py for DATA_ROOT):
  <dataset>_loc_cv_data      per window: 5 statistics of every channel (mean, std, min, max, mean absolute difference
                             between consecutive samples), label, subject; per subject: number of raw samples, sum and
                             sum of outer products of the raw signals (for the in-view correlation matrices)
  <dataset>_loc_window_sums  per training / validation window: sum and sum of outer products of its raw samples
                             (stability experiments)
"""
import os
import argparse
import numpy as np
import pandas as pd
import torch
from data_loading import DATA_ROOT

T_WIN, STEP = 128, 64
ch = lambda sensors: [3 * s + c for s in sensors for c in range(3)]   # channels x, y, z of the given sensors


def raw_stats(X):
    """X: (W, L, C) raw windows -> (W, C, 5) statistics."""
    d = X[:, 1:] - X[:, :-1]
    return torch.stack([X.mean(1), X.std(1), X.min(1).values, X.max(1).values, d.abs().mean(1)], dim=2)


def window_sums(Xj):
    """Per-window sum and sum of outer products of the raw samples of Xj (W, L, C)."""
    return Xj.sum(dim=1), torch.einsum("wlc,wld->wcd", Xj, Xj).float()


# ---------------------------------------------------------------------------------------------- MHEALTH and REALDISP
def mode(y):
    vals, cnt = np.unique(y, return_counts=True)
    return vals[cnt.argmax()]


def sliding_windows(X, y):
    """Windows of the concatenated logs: start every STEP samples, label = most frequent label."""
    starts = range(0, len(X) - T_WIN, STEP)
    return np.array([X[i:i + T_WIN] for i in starts]), np.array([mode(y[i:i + T_WIN]) for i in starts])


LOGS = {
    "mhealth": dict(
        file=lambda raw, s: os.path.join(raw, f"mHealth_subject{s}.log"), sep="\t", label_col=23,
        keep=lambda y: y != 0, label=lambda y: y - 1,
        acc=[5, 6, 7, 14, 15, 16], gyr=[8, 9, 10, 17, 18, 19],            # left ankle, right lower arm
        splits=dict(train=[1, 3, 4, 5, 7, 8], val=[6, 10], test=[2, 9]),
        views=[(ch([0]), ch([0])), (ch([1]), ch([1]))]),                   # left ankle | right lower arm
    "realdisp": dict(
        file=lambda raw, s: os.path.join(raw, f"subject{s}_ideal.log"), sep=r"\s+", label_col=119,
        keep=lambda y: np.isin(y, [10, 11, 29, 31, 9, 32, 33, 3, 2, 1]),
        label=lambda y: pd.Series(y).map({l: i for i, l in enumerate([10, 11, 29, 31, 9, 32, 33, 3, 2, 1])}).to_numpy(),
        # 2 time stamps, then 9 sensors (RLA, RUA, BACK, LUA, LLA, RC, RT, LT, LC) x 13 values (acc, gyro, mag, quaternion)
        acc=[2 + 13 * s + c for s in range(9) for c in range(3)], gyr=[5 + 13 * s + c for s in range(9) for c in range(3)],
        splits=dict(train=list(range(1, 10)), val=[10, 11, 12], test=[13, 14, 15, 16, 17]),
        views=[(ch([0, 1, 2, 3, 4]), ch([0, 1, 2, 3, 4])), (ch([5, 6, 7, 8]), ch([5, 6, 7, 8]))]),   # upper | lower body
}


def from_logs(name, raw):
    cfg = LOGS[name]
    out = dict(views=cfg["views"], n_acc=len(cfg["acc"]), splits=cfg["splits"], windows={})
    pooled = []
    for split, subjects in cfg["splits"].items():
        logs = [pd.read_csv(cfg["file"](raw, s), sep=cfg["sep"], header=None) for s in subjects]
        rows = np.concatenate([np.full(int(cfg["keep"](d[cfg["label_col"]].to_numpy()).sum()), s)
                               for d, s in zip(logs, subjects)])               # subject of every kept sample
        df = pd.concat(logs, axis=0, ignore_index=True)
        df = df[cfg["keep"](df[cfg["label_col"]].to_numpy())]
        y = cfg["label"](df[cfg["label_col"]].to_numpy())
        A, ya = sliding_windows(df[cfg["acc"]].to_numpy(float), y)
        G, yg = sliding_windows(df[cfg["gyr"]].to_numpy(float), y)
        assert (ya == yg).all()
        subj = rows[np.arange(0, len(rows) - T_WIN, STEP) + T_WIN // 2]       # subject of the middle sample
        Xj = torch.cat([torch.FloatTensor(A), torch.FloatTensor(G)], dim=2).double()   # acc channels, then gyro
        sums = {}
        for s in np.unique(subj):
            Z = Xj[torch.from_numpy(subj == s)].reshape(-1, Xj.shape[2])
            sums[int(s)] = dict(n=Z.shape[0], s=Z.sum(0), ss=Z.T @ Z)
        out["windows"][split] = dict(stats=raw_stats(Xj).float(), y=torch.LongTensor(ya).long(),
                                     subj=torch.from_numpy(subj.astype(np.int64)), sums=sums)
        if split in ("train", "val"):                    # pooled order of load_cv_fold: training, then validation
            pooled.append(Xj)
        print(f"  {name} {split}: {len(ya)} windows, subjects {dict(zip(*np.unique(subj, return_counts=True)))}", flush=True)
    s, ss = window_sums(torch.cat(pooled, dim=0))
    sums = dict(s=s, ss=ss, L=T_WIN, n_train=len(out["windows"]["train"]["y"]), n_val=len(out["windows"]["val"]["y"]))
    return out, sums


# ------------------------------------------------------------------------------------------------------------- DSADS
DSADS_UNITS = ["T", "RA", "LA", "RL", "LL"]


def dsads(raw):
    acc = [9 * u + c for u in range(5) for c in range(3)]      # acc x, y, z of T, RA, LA, RL, LL
    gyr = [9 * u + 3 + c for u in range(5) for c in range(3)]  # gyro x, y, z of T, RA, LA, RL, LL
    per_subject = {}
    for p in range(1, 9):
        W, Y = [], []
        for a in range(1, 20):
            X = np.concatenate([np.loadtxt(os.path.join(raw, f"a{a:02d}", f"p{p}", f"s{s:02d}.txt"), delimiter=",")
                                for s in range(1, 61)], axis=0)          # the 5-minute recording (7500 x 45)
            X = X[:, acc + gyr]
            wins = [X[s:s + T_WIN] for s in range(0, X.shape[0] - T_WIN + 1, STEP)]
            W += wins; Y += [a - 1] * len(wins)
        per_subject[p] = (np.stack(W), np.array(Y, dtype=np.int64))
        print(f"  dsads subject {p}: {len(Y)} windows", flush=True)
    splits = dict(train=[1, 2, 3, 4], val=[5, 6], test=[7, 8])
    unit = lambda names: [3 * DSADS_UNITS.index(u) + c for u in names for c in range(3)]
    views = [(unit(["T", "RA", "LA"]), unit(["T", "RA", "LA"])), (unit(["RL", "LL"]), unit(["RL", "LL"]))]
    out = dict(views=views, n_acc=15, splits=splits, windows={},
               info=dict(rate_hz=25, step=64, channels="acc T,RA,LA,RL,LL (xyz) then gyro T,RA,LA,RL,LL (xyz)",
                         classes=list(range(1, 20)), views="torso+arms | legs"))
    ws_s, ws_ss = [], []
    for split in ["train", "val", "test"]:
        St, Y, Sb, sums = [], [], [], {}
        for subj in splits[split]:
            X, y = per_subject[subj]
            Xt = torch.from_numpy(X)
            St.append(raw_stats(Xt).float()); Y.append(torch.from_numpy(y)); Sb.append(torch.full((len(y),), int(subj)))
            Z = Xt.reshape(-1, Xt.shape[2])
            sums[int(subj)] = dict(n=Z.shape[0], s=Z.sum(0), ss=Z.T @ Z)
            if split in ("train", "val"):
                s, ss = window_sums(Xt)
                ws_s.append(s); ws_ss.append(ss)
        out["windows"][split] = dict(stats=torch.cat(St), y=torch.cat(Y).long(), subj=torch.cat(Sb).long(), sums=sums)
        print(f"  dsads {split}: {len(out['windows'][split]['y'])} windows, subjects {splits[split]}", flush=True)
    sums = dict(s=torch.cat(ws_s), ss=torch.cat(ws_ss), L=T_WIN, n_train=len(out["windows"]["train"]["y"]),
                n_val=len(out["windows"]["val"]["y"]))
    return out, sums


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["mhealth", "realdisp", "dsads"])
    p.add_argument("--raw", required=True, help="folder with the raw files (see the docstring)")
    args = p.parse_args()
    cv, sums = dsads(args.raw) if args.dataset == "dsads" else from_logs(args.dataset, args.raw)
    folder = os.path.join(DATA_ROOT, args.dataset)
    os.makedirs(folder, exist_ok=True)
    for obj, suffix in ((cv, "loc_cv_data"), (sums, "loc_window_sums")):
        f = os.path.join(folder, f"{args.dataset}_{suffix}")
        torch.save(obj, f)
        print(f"  -> {f} ({os.path.getsize(f) / 1e6:.1f} MB)")
