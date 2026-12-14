"""Reading the raw connectivity matrices, the saved results and the demographics."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ATLASES, DEMOGRAPHICS, GROUPS, RESTRICTED, RESULTS, RUN


def find_matrices(raw_dir, atlas: str, group: str) -> list[Path]:
    """Connectivity-matrix files of one atlas and group, sorted by subject."""
    name = ATLASES[atlas]
    pattern = "*_connmatrix.txt"
    # Young Adult: <subject>/<run>/...   Aging: <subject>/V1/<run>/...
    base = Path(raw_dir) / GROUPS[group]
    level = "*" if group == "young_adult" else "*/V1"
    return sorted(base.glob(f"{level}/{RUN}/{name}/{pattern}"))


def subject_id(path) -> str:
    return Path(path).name.split("_")[0]


def load_matrix(path) -> np.ndarray:
    return np.loadtxt(path)


def load_results(kind: str, atlas: str, group: str) -> pd.DataFrame:
    """Load one results table; ``kind`` is a folder name inside ``results/``."""
    df = pd.read_csv(RESULTS / kind / f"{group}_{atlas}.csv", dtype={"subject": str})
    if "density" in df:
        df["density"] = df["density"].round(2)
    return df


def load_demographics(group: str) -> pd.DataFrame:
    """Subject, sex (F/M) and age of one group.

    The HCP Aging table is under the NDA data-use terms and is not distributed
    with this repository; see data/restricted/README.md.
    """
    if group == "young_adult":
        return pd.read_csv(DEMOGRAPHICS / "young_adult.csv", dtype={"subject": str})

    path = RESTRICTED / "HCP_Aging_all_subjects.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/restricted/README.md to obtain it.")
    df = pd.read_csv(path, usecols=["src_subject_id", "sex", "interview_age"])
    df = df.iloc[1:]  # the second line of the file describes the columns
    return pd.DataFrame({
        "subject": df["src_subject_id"],
        "sex": df["sex"],
        "age": df["interview_age"].astype(int) // 12,
    }).reset_index(drop=True)


def load_with_demographics(kind: str, atlas: str, group: str) -> pd.DataFrame:
    return load_results(kind, atlas, group).merge(load_demographics(group), on="subject", how="inner")
