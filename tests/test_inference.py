"""Step 5 automated tests: scan-order invariance, missing channel error, and CSV schema."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
from src.predict import predict_single_sample
from src.config import ARTIFACTS_DIR, DATA_DIR, TARGETS

@pytest.fixture
def bundle():
    bundle_path = ARTIFACTS_DIR / "model_bundle.joblib"
    if not bundle_path.exists():
        pytest.skip("Frozen bundle not found - run pipeline first")
    return joblib.load(bundle_path)

@pytest.fixture
def sample_data(bundle):
    # Use one of the blind samples [2, 4, 13, 18, 21, 27]
    from src.data_loader import load_dataset
    dataset = load_dataset(DATA_DIR)
    scanner_id = 74
    sample_id = 2
    sub = dataset["blind"][
        (dataset["blind"]["scanner_id"] == scanner_id) &
        (dataset["blind"]["sample_id"] == sample_id)
    ].sort_values("repeat_id")
    raw_scans = np.vstack(sub["spectra"].to_list())
    wavenumbers = dataset["scanners"][scanner_id]["wavenumbers"]
    return scanner_id, raw_scans, wavenumbers

def test_scan_order_invariance(bundle, sample_data):
    scanner_id, raw_scans, wavenumbers = sample_data

    # Predict original order
    res1 = predict_single_sample(bundle, scanner_id, raw_scans, wavenumbers)

    # Predict shuffled order
    shuffled_scans = raw_scans[np.random.permutation(3)]
    res2 = predict_single_sample(bundle, scanner_id, shuffled_scans, wavenumbers)

    for target in TARGETS:
        assert np.isclose(res1[target], res2[target], atol=1e-6)

def test_missing_channel_error(bundle, sample_data):
    scanner_id, raw_scans, wavenumbers = sample_data

    # Modify wavenumbers to have different length
    bad_wavenumbers = wavenumbers[:-1]

    with pytest.raises(ValueError, match="Wavenumber grid length"):
        predict_single_sample(bundle, scanner_id, raw_scans, bad_wavenumbers)

def test_predictions_csv_schema():
    # Verify predictions.csv was generated and has exact columns
    csv_path = Path("outputs/predictions.csv")
    if not csv_path.exists():
        pytest.skip("predictions.csv not found - run predict CLI first")

    df = pd.read_csv(csv_path)
    expected_cols = ["scanner_id", "sample_id", "TLC/SUM", "Starch/SUM", "review"]
    assert list(df.columns) == expected_cols
    assert len(df) == 42

def test_review_flag_is_integer():
    csv_path = Path("outputs/predictions.csv")
    if not csv_path.exists():
        pytest.skip("predictions.csv not found")

    df = pd.read_csv(csv_path)
    assert df["review"].isin([0, 1]).all()
    assert df["review"].dtype == int

def test_scanner_id_is_integer():
    csv_path = Path("outputs/predictions.csv")
    if not csv_path.exists():
        pytest.skip("predictions.csv not found")

    df = pd.read_csv(csv_path)
    assert df["scanner_id"].dtype == int
