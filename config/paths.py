# config/paths.py
import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.abspath(os.path.expanduser(os.environ.get("OASIS_DATA_ROOT", os.path.join(BASE_DIR, "data"))))
OASIS_DIR = os.path.join(DATA_DIR, "oasis1")
RUNS_DIR = os.path.abspath(os.path.expanduser(os.environ.get("OASIS_RUNS_ROOT", os.path.join(BASE_DIR, "runs"))))

# OASIS-specific paths
OASIS_CSV_PATH = os.path.join(OASIS_DIR, "oasis_cross-sectional.csv")

def get_subject_paths(subject_id):
    subject_dir = os.path.join(OASIS_DIR, subject_id)
    gray_matter_path = os.path.join(subject_dir, f"mwrc1{subject_id}_mpr_anon_fslswapdim_bet.nii.gz")
    white_matter_path = os.path.join(subject_dir, f"mwrc2{subject_id}_mpr_anon_fslswapdim_bet.nii.gz")
    return gray_matter_path, white_matter_path
