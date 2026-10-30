"""
ABIDE (ABIDE Preprocessed, http://preprocessed-connectomes-project.org/abide/): cortical thickness of 62 regions
(view 1) and gray-matter volumes of 68 regions (view 2) of 1035 subjects, target = age.

Following the instructions of ABIDE Preprocessed, download the phenotypic file Phenotypic_V1_0b_preprocessed1.csv into
a folder, then run
    python data_folder/prepare_abide.py --raw_dir <folder>
For every subject (FILE_ID) of the phenotypic file, this downloads from the public fcp-indi S3 bucket
  - the regional cortical thickness computed by the ANTs pipeline, <FILE_ID>_roi_thickness.txt; subjects without a
    thickness file (e.g. FILE_ID "no_filename") are skipped, leaving 1035 subjects;
  - the FreeSurfer (5.1) statistics of the Destrieux atlas of the left hemisphere, <FILE_ID>/stats/lh.aparc.a2009s.stats.
View 1: mean thickness of the 62 cortical regions (Mindboggle labels > 1000, i.e. 31 regions per hemisphere,
https://mindboggle.readthedocs.io/en/latest/labels.html). Target: AGE_AT_SCAN.
View 2: gray-matter volume (GrayVol) of the Destrieux regions of the left hemisphere. The volumes of each subject are
stacked by position in the order of its statistics file, and the columns with missing values are removed. The files of
1024 subjects list all 74 regions; the files of 11 subjects lack some regions (OHSU_0050156, UM_1_0050272,
UM_1_0050277, UM_1_0050283, UM_1_0050288, UM_1_0050299, UM_1_0050327, Yale_0050624, NYU_0051029, Stanford_0051199,
UCLA_2_0051296), and two of them (UM_1_0050277, UCLA_2_0051296) list only 68. Hence the last 6 columns are removed
(for a complete file the regions S_precentral-sup-part, S_suborbital, S_subparietal, S_temporal_inf, S_temporal_sup,
S_temporal_transverse), leaving 68 features, and for the 11 subjects with an incomplete file the values after a missing
region are shifted by one column for each missing region. This is the data used in the paper.
The downloaded files are kept in <folder>/downloads/, so that the script can be re-run without downloading again.
Output: <DATA_ROOT>/abide/abide_X1.npy, abide_X2.npy, abide_y.npy (see data_folder/data_loading.py for DATA_ROOT)
"""
import io
import os
import argparse
import urllib.error
import urllib.request
import numpy as np
import pandas as pd
from data_loading import DATA_ROOT

S3 = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs/"
THICKNESS_URL = S3 + "ants/roi_thickness/{}_roi_thickness.txt"
FREESURFER_URL = S3 + "freesurfer/5.1/{}/stats/lh.aparc.a2009s.stats"


def download(url, cache):
    """Text of url, cached in the file cache; None if it cannot be downloaded."""
    if not os.path.exists(cache):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                text = response.read().decode()
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  not available: {url} ({e})")
            return None
        with open(cache, "w") as fh:
            fh.write(text)
    with open(cache) as fh:
        return fh.read()


def thickness(text):
    """<FILE_ID>_roi_thickness.txt: tab-separated header line and one line of values; the first two columns are not
    regions."""
    table = pd.read_csv(io.StringIO(text), sep="\t")
    return table.iloc[0, 2:].astype(float).rename(lambda c: c.strip())


def gray_volumes(text):
    """lh.aparc.a2009s.stats: one line per region (StructName NumVert SurfArea GrayVol ...); GrayVol of every line, in
    the order of the file."""
    rows = [l.split() for l in text.splitlines() if l.strip() and not l.startswith("#")]
    return [float(r[3]) for r in rows]


p = argparse.ArgumentParser()
p.add_argument("--raw_dir", required=True, help="folder with Phenotypic_V1_0b_preprocessed1.csv")
args = p.parse_args()
pheno = pd.read_csv(os.path.join(args.raw_dir, "Phenotypic_V1_0b_preprocessed1.csv"))
cache = os.path.join(args.raw_dir, "downloads")
os.makedirs(cache, exist_ok=True)

rows, vols, file_ids = [], [], []
subjects = pheno["FILE_ID"].unique()
for i, file_id in enumerate(subjects):
    text = download(THICKNESS_URL.format(file_id), os.path.join(cache, f"{file_id}_roi_thickness.txt"))
    if text is None:                    # e.g. subjects with FILE_ID "no_filename"
        continue
    stats = download(FREESURFER_URL.format(file_id), os.path.join(cache, f"{file_id}_lh.aparc.a2009s.stats"))
    if stats is None:
        raise RuntimeError(f"{file_id}: thickness available but no FreeSurfer statistics")
    rows.append(thickness(text))
    vols.append(gray_volumes(stats))
    file_ids.append(file_id)
    if (i + 1) % 100 == 0:
        print(f"{i + 1} / {len(subjects)} subjects", flush=True)

thick = pd.DataFrame(rows, index=file_ids)
cortical = [c for c in thick.columns if c.startswith("Mean_") and int(c.split("_")[1]) > 1000]
# one row per subject, the volumes stacked by position (rows of incomplete files are padded with NaN at the end);
# the columns with missing values are removed (see the module docstring)
volumes = pd.DataFrame(vols, index=file_ids).dropna(axis=1, how="any")
volumes.columns = [f"GrayVol_{j}" for j in range(volumes.shape[1])]
df = thick[cortical].join(volumes).join(pheno.set_index("FILE_ID")["AGE_AT_SCAN"], how="inner")

os.makedirs(os.path.join(DATA_ROOT, "abide"), exist_ok=True)
for suffix, a in (("X1", df[cortical]), ("X2", df[volumes.columns]), ("y", df["AGE_AT_SCAN"])):
    np.save(os.path.join(DATA_ROOT, "abide", f"abide_{suffix}.npy"), a.to_numpy(float))
print(f"ABIDE: {len(df)} subjects, {len(cortical)} thickness and {volumes.shape[1]} volume features")
