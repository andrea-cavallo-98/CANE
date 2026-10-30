"""
Train the configuration selected in the paper (configs/selected_configs.json) for a model and a dataset.

    python train_selected.py --model cane --dset adni1                   # CANE on ADNI1, Table 1
    python train_selected.py --model vnn --dset abide --views one        # VNN on the best single view, Table 1
    python train_selected.py --model cane_cross_view --dset mhealth_loc_stats    # ablation, Table 4
    python train_selected.py --model cane --dset adni1 --stability       # stability protocol, Figure 3
    python train_selected.py --list                                      # all selected configurations
    python train_selected.py --model cane --dset adni1 --nEpochs 2       # further arguments go to the training script

Models: cane, vnn, mlp, pca, spca, cca, rcca, pls, kcca, dcca, sdgcca (code not included, see the README), tocca
(main experiment), cane_in_view, cane_cross_view (ablation). Datasets: adni1, adni2, adni3, abide, mhealth_loc_stats,
realdisp_loc_stats, dsads_loc_stats. The configuration is trained on the 4 cross-validation folds and evaluated on the
test set; the result (validation and test metric per fold) is written to runs/<experiment>/<configuration>.json.
"""
import os
import sys
import json
import shlex
import argparse
import subprocess

REPO = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser()
p.add_argument("--model")
p.add_argument("--dset")
p.add_argument("--views", default="both", choices=["both", "one"], help="both views, or the best single view")
p.add_argument("--stability", action="store_true", help="also run the stability protocol (cane, vnn, cca)")
p.add_argument("--list", action="store_true", help="list the selected configurations")
p.add_argument("--dry_run", action="store_true", help="print the command only")
p.add_argument("--configs", default=os.path.join(REPO, "configs", "selected_configs.json"))
args, extra = p.parse_known_args()

with open(args.configs) as fh:
    selected = json.load(fh)
if args.list:
    for e in selected:
        print(f"{e['experiment']:9s} {e['model']:16s} {e['group']:4s} {e['dset']:20s} {e['name']}")
    sys.exit()

match = [e for e in selected if e["model"] == args.model and e["dset"] == args.dset and e["group"] == args.views]
if len(match) != 1:
    sys.exit(f"no selected configuration for model {args.model}, dataset {args.dset}, views {args.views} (see --list)")
e = match[0]
cmd = shlex.split(e["command"])
cmd[0] = sys.executable
if not os.path.exists(os.path.join(REPO, cmd[1])):
    sys.exit(f"{cmd[1]} is not included in this repository (see the README, section Third-party code)")
if args.stability:
    if e["experiment"] != "main" or e["group"] != "both" or e["model"] not in ("cane", "vnn", "cca"):
        sys.exit("the stability protocol is run for the selected cane, vnn and cca configurations (both views)")
    i = cmd.index("--out_name") + 1
    cmd[i] = cmd[i].replace("runs/main/", "runs/stability/")
    cmd += ["--stability", "True"]
cmd += extra
print(" ".join(cmd), flush=True)
if not args.dry_run:
    sys.exit(subprocess.run(cmd, cwd=REPO).returncode)
