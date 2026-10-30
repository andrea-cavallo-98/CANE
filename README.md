# Two-View Representation Learning with Canonical Correlation Neural Networks

Code to train the models of the paper, with the hyperparameter configurations selected in the experiments. A
CAnonical correlation NEural network (CANE) processes two data views with an in-view stage (covariance filters on the
in-view covariance of each view) and a cross-view stage (covariance filters on the matrices A11 = A12 A12^T and
A22 = A12^T A12 built from the cross-view covariance A12 of the in-view outputs), followed by a readout that solves the
downstream task.

## Repository structure

```
models/            models.py: CANE (class CCANN) and VNN; layers.py: covariance filters;
                   baselines: dcca.py, kcca.py, reg_cca.py, cca_base.py (adapted from mvlearn),
                   tocca.py (TOCCA, ported from Keras to PyTorch)
training/          one script per model family, one hyperparameter configuration per call:
                   train_cane.py, train_vnn.py, train_baselines.py (MLP, PCA, SPCA, CCA, RCCA, PLS, KCCA, DCCA),
                   train_tocca.py
data_folder/       data_loading.py (datasets, splits, cross-validation folds) and the preparation scripts
                   prepare_adni.py, prepare_abide.py, prepare_har.py; datasets/ (data, not included)
utils/             command-line arguments and covariance helpers (utils.py), stability protocol (stability.py)
configs/           selected_configs.json / .csv: the configuration selected in the paper for every model, dataset and
                   group of views (Tables 1 and 4), with its training command
train_selected.py  trains the selected configuration of a model on a dataset
LICENSE            GNU General Public License v3.0
```

## Installation

Python 3.9 or later with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

The experiments of the paper were run with PyTorch 2.1.1 on NVIDIA A40 GPUs. The code was also tested on CPU with
Python 3.11, PyTorch 2.14, NumPy 2.4, SciPy 1.17, pandas 3.0, scikit-learn 1.9 and matplotlib 3.11.
All scripts run on a GPU if one is available and on the CPU otherwise.

## Data

The datasets are not included. Download them from the sources below (ADNI and ABIDE require accepting their data
usage agreements) and run the preparation scripts, which write the files used by `data_folder/data_loading.py` to
`data_folder/datasets/` (or to the folder given by the environment variable `CANE_DATA_DIR`). Run all commands from
the repository root.

**ADNI (ADNI1, ADNI2, ADNI3).** From the LONI Image and Data Archive (https://ida.loni.usc.edu/, ADNI data access
required), download the ADSP Phenotype Harmonization Consortium table of harmonized FreeSurfer measures,
`ADSP_PHC_T1_FS_<date>.csv` (the experiments used the release of 10 June 2025), then

```
python data_folder/prepare_adni.py --csv /path/to/ADSP_PHC_T1_FS_10Jun2025.csv
```

For each ADNI phase, one scan per patient is kept (the earliest), with the 68 regional cortical thickness measures
(view 1), the 68 regional volumes (view 2) and the age at the scan (target): 801, 1142 and 1080 patients.

**ABIDE** (ABIDE Preprocessed, http://preprocessed-connectomes-project.org/abide/). Following the instructions there,
download the phenotypic file `Phenotypic_V1_0b_preprocessed1.csv` into a folder, then run

```
python data_folder/prepare_abide.py --raw_dir <folder>
```

For each subject (`FILE_ID`) this downloads, from the public fcp-indi S3 bucket, the regional cortical thickness
computed by the ANTs pipeline (`<FILE_ID>_roi_thickness.txt`) and the FreeSurfer 5.1 statistics of the Destrieux atlas
of the left hemisphere (`<FILE_ID>/stats/lh.aparc.a2009s.stats`). Subjects without a thickness file are skipped,
leaving 1035. View 1 is the mean thickness of the 62 cortical regions (Mindboggle labels > 1000, i.e. 31 per hemisphere,
[labels](https://mindboggle.readthedocs.io/en/latest/labels.html)); the target is `AGE_AT_SCAN`. View 2 is the
gray-matter volume of the Destrieux regions of the left hemisphere: the volumes of each subject are stacked by position
in its statistics file and the columns with missing values are removed. Since the files of two subjects list only 68
of the 74 regions, this leaves 68 features (for complete files, all regions but the last 6), and for the 11 subjects
with an incomplete file the values after a missing region are shifted; see `prepare_abide.py` for the details. This
results in about 1% of the subjects (11 of 1035) having partly misaligned view 2 features. It does not affect view 1
or the target. The downloads are kept in `<folder>/downloads/`.

**MHEALTH, REALDISP, DSADS (motion sensors).** From the UCI Machine Learning Repository:
[MHEALTH](https://archive.ics.uci.edu/dataset/319/mhealth+dataset) (files `mHealth_subject<i>.log`),
[REALDISP](https://archive.ics.uci.edu/dataset/305/realdisp+activity+recognition+dataset) (files
`subject<i>_ideal.log`), [DSADS](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities) (folders
`a01`-`a19`/`p1`-`p8`/`s01`-`s60.txt`), then

```
python data_folder/prepare_har.py --dataset mhealth  --raw /path/to/MHEALTHDATASET
python data_folder/prepare_har.py --dataset realdisp --raw /path/to/realdisp
python data_folder/prepare_har.py --dataset dsads    --raw /path/to/dsads/data
```

The two views are sensor locations, with the accelerometer and gyroscope channels (3 axes each) of each sensor:
MHEALTH left ankle | right lower arm (wrist), REALDISP upper body (5 sensors) | lower body (4 sensors), DSADS torso and
arms | legs. The signals are cut into windows of 128 samples with 50% overlap; the node features of a window are 5
statistics of every channel (mean, standard deviation, minimum, maximum, mean absolute difference between consecutive
samples), and the in-view covariances are the correlation matrices of the raw signals of the training windows. See the
docstring of `prepare_har.py` for the activities, sampling rates and subject splits.

**Splits.** Brain data: 20% of the patients form a fixed test set, the remaining patients are split into 4 random
folds. Motion sensor data: fixed test subjects (MHEALTH 2, 9; REALDISP 13-17; DSADS 7, 8), the remaining subjects are
split into 4 folds (fold k validates the subjects sorted(subjects)[k::4]). Every configuration is trained once per
fold (seed = fold index) and evaluated on the test set; Table 3 of the paper lists the sizes.

## Training a model

Every training script trains one configuration on the 4 cross-validation folds (one run per fold, seed = fold index)
and evaluates it on the test set. It writes a JSON file with the validation and test metric of every fold (MAE for the
brain data, accuracy for the motion sensor data), the number of trainable parameters and the number of epochs.

The configurations selected in the paper (by grid search on the mean validation metric over the folds, Appendix G.3)
are listed in `configs/selected_configs.csv`, with their exact command; `train_selected.py` runs them:

```
python train_selected.py --model cane --dset adni1                  # CANE on ADNI1 (Table 1)
python train_selected.py --model vnn --dset abide --views one       # VNN on the best single view (Table 1)
python train_selected.py --model tocca --dset dsads_loc_stats       # a baseline (Table 1)
python train_selected.py --model cane_in_view --dset adni2          # ablation (Table 4)
python train_selected.py --model cane --dset adni1 --stability      # stability protocol (Figure 3)
python train_selected.py --list                                     # all selected configurations
python train_selected.py --model cane --dset adni1 --nEpochs 2      # further arguments go to the training script
```

Models: `cane`, `vnn`, `mlp`, `pca`, `spca`, `cca`, `rcca`, `pls`, `kcca`, `dcca`, `sdgcca`, `tocca`, and the CANE
ablations `cane_in_view`, `cane_cross_view`. Datasets: `adni1`, `adni2`, `adni3`, `abide`, `mhealth_loc_stats`,
`realdisp_loc_stats`, `dsads_loc_stats`. Results are written to `runs/<experiment>/<configuration>.json`. The code of
the SDGCCA baseline is not included (see [Third-party code](#third-party-code)), so `--model sdgcca` does not run; its
selected configurations are still listed in `configs/`.

Any other configuration can be trained with the scripts in `training/`, for example

```
python training/train_cane.py --dset adni1 --hidden_vnn_sizes 64 --hidden_sizes 64,64 --hidden_mlp_sizes 64,128 \
    --K 1 --dropout 0.3 --weight_decay 1e-5 --batchSize 2000 --out_name runs/example/cane_adni1
```

CANE options: `--hidden_vnn_sizes` (sizes of the L_v in-view layers), `--hidden_sizes` (in-view output size, then the
sizes of the L_c cross-view layers), `--hidden_mlp_sizes` (embedding size F per node, then the hidden sizes of the
readout MLP), `--K` (filter order), `--use_layer_norm`, `--dropout`, `--weight_decay`, `--ablation_type in_view|cross_view`,
`--stability True` (stability protocol of `utils/stability.py`). `python training/<script> --help` lists all options;
the defaults are the training settings of the paper (Adam, learning rate 0.01, at most 1000 epochs, early stopping
patience 100, trace-normalized covariances).

## Notes on reproducibility

- Seeds: run `it` (fold `it`) sets `torch.manual_seed(it)` before building a model (CANE, VNN), all seeds
  (TOCCA), or the PyTorch and NumPy seeds (baselines; the scikit-learn readout MLP uses `random_state=it`). On the CPU,
  runs are deterministic. GPU runs are not bit-wise reproducible (non-deterministic CUDA kernels), and results vary
  slightly across hardware and library versions, typically well within the standard deviations over the folds.
- The number of trainable parameters counts every parameter of the model, including normalization layers that are
  created for every covariance-filter layer.

## Third-party code

- `models/cca_base.py`, `kcca.py`, `reg_cca.py`, `dcca.py`: from mvlearn release 0.5.0 (https://github.com/mvlearn/mvlearn,
  MIT License, Copyright (c) 2020 The mvlearn developers). `kcca.py` (KMCCA) and `reg_cca.py` (MCCA) are unchanged
  apart from the imports; the changes in `dcca.py` and `cca_base.py` are listed in their headers and marked with
  `# CHANGE`.
- `models/tocca.py`, `training/train_tocca.py`: PyTorch port of the official TOCCA implementation
  (https://github.com/hdcouture/TOCCA, MIT License, Copyright (c) 2019 Heather Couture); every change is marked with
  `# CHANGE:`.

**SDGCCA (not included).** The SDGCCA baseline of the paper was adapted from the official implementation,
https://github.com/DMCB-GIST/SDGCCA. That repository has no license, so its code cannot be redistributed and our
adaptation is not part of this repository. The original code can be obtained from that repository. The
hyperparameters selected for SDGCCA are listed in `configs/selected_configs.csv`.

## License

This code is released under the GNU General Public License v3.0 (see `LICENSE`). The files adapted from mvlearn and
TOCCA listed under [Third-party code](#third-party-code) remain under their original MIT licenses.
