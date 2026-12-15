"""Names and paths shared by every script and notebook."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ATLAS_REGIONS = ROOT / "data" / "atlas_regions"
DEMOGRAPHICS = ROOT / "data" / "demographics"
RESTRICTED = ROOT / "data" / "restricted"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# short name -> folder/file name used by the Zenodo dataset (10.5281/zenodo.6770120)
ATLASES = {
    "brainnetome": "fsaverage.BN_Atlas.32k_fs_LR_246regions",
    "gordon": "Gordon333.32k_fs_LR_Tian_Subcortex_S1_3T",
    "glasser": "GlasserFreesurfer",
}
GROUPS = {
    "young_adult": "HCPYoungAdult",
    "aging": "HCPAging",
}
ATLAS_LABELS = {"brainnetome": "Brainnetome", "gordon": "Gordon", "glasser": "Glasser"}
GROUP_LABELS = {"young_adult": "Young Adult", "aging": "Aging"}

RUN = "rfMRI_REST1"
DENSITY_STEP = 0.01
