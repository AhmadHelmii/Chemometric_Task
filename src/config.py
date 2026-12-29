"""Central configuration constants for the Chemometrics Review Task."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
OUTPUTS_DIR = ROOT_DIR / "outputs"

SOURCE_SCANNERS = [3, 4, 11, 22, 52]
TRANSFER_TEST_SCANNER = 41
FINAL_SCANNER = 74
ALL_SCANNERS = [3, 4, 11, 22, 41, 52, 74]

TARGETS = ["TLC/SUM", "Starch/SUM"]
RANDOM_SEED = 42
