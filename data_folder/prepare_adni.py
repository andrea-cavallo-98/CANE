"""
ADNI1, ADNI2 and ADNI3: cortical thickness (view 1) and volume (view 2) of 68 brain regions, target = age.

Input: the ADSP Phenotype Harmonization Consortium (ADSP-PHC) table of harmonized FreeSurfer measures,
ADSP_PHC_T1_FS_<date>.csv, downloaded from the LONI Image and Data Archive (https://ida.loni.usc.edu/, ADNI data
access required; the experiments used the version of 10 Jun 2025).

For every ADNI phase, one scan per patient (the earliest scan date), patients without age removed; features:
the 68 regional cortical thickness measures (columns *_thickness_combat, the mean thickness per hemisphere excluded)
and the 68 regional volumes (columns *_volume_combat); target: PHC_Age_T1.

    python data_folder/prepare_adni.py --csv /path/to/ADSP_PHC_T1_FS_10Jun2025.csv
Output: <DATA_ROOT>/adni/adni{1,2,3}_X1.npy, _X2.npy, _y.npy (see data_folder/data_loading.py for DATA_ROOT)
"""
import os
import argparse
import numpy as np
import pandas as pd
from data_loading import DATA_ROOT

p = argparse.ArgumentParser()
p.add_argument("--csv", required=True, help="ADSP_PHC_T1_FS_<date>.csv")
args = p.parse_args()

df = pd.read_csv(args.csv)
thickness_columns = [c for c in df.columns if c.endswith("_thickness_combat") and "MeanThickness" not in c]
volume_columns = [c for c in df.columns if c.endswith("_volume_combat")]
assert len(thickness_columns) == 68 and len(volume_columns) == 68, (len(thickness_columns), len(volume_columns))
label_column = "PHC_Age_T1"
os.makedirs(os.path.join(DATA_ROOT, "adni"), exist_ok=True)

for phase in ["ADNI1", "ADNI2", "ADNI3"]:
    d = df[df["PHASE"] == phase].copy()
    d = d.loc[d.groupby("PTID")["PHC_SCANDATE"].idxmin()]      # one scan per patient: the earliest one
    d = d.dropna(subset=[label_column])
    name = phase.lower()
    np.save(os.path.join(DATA_ROOT, "adni", f"{name}_X1.npy"), d[thickness_columns].to_numpy(dtype=float))
    np.save(os.path.join(DATA_ROOT, "adni", f"{name}_X2.npy"), d[volume_columns].to_numpy(dtype=float))
    np.save(os.path.join(DATA_ROOT, "adni", f"{name}_y.npy"), d[label_column].to_numpy(dtype=float))
    print(f"{phase}: {len(d)} patients, {len(thickness_columns)} thickness and {len(volume_columns)} volume features")
