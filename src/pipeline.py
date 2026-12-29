"""End-to-end orchestrator: runs Steps 1-4 and freezes models for Step 5."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression

from src.config import (
    DATA_DIR,
    OUTPUTS_DIR,
    ARTIFACTS_DIR,
    SOURCE_SCANNERS,
    TRANSFER_TEST_SCANNER,
    FINAL_SCANNER,
    TARGETS,
    RANDOM_SEED,
)
from src.data_loader import (
    run_audit,
    load_source_on_common_grid,
    load_scanner_on_common_grid,
    load_dataset,
    decode_reading_id,
    _interpolate_spectrum_to_grid
)
from src.calibration import run_calibration, select_n_components, _wavenumber_columns
from src.transfer import run_transfer, kennard_stone
from src.evaluation import run_evaluation, ReviewFlagger
from src.preprocessing import SNVTransformer
from src.report import build_reports

N_STANDARDS = 6
N_PCA_COMPONENTS = 5
PERCENTILE = 99.0


def build_frozen_bundle() -> dict:
    """Freeze models and compute transfer biases on all source data + standards."""
    print("=" * 78)
    print("BUILDING FROZEN MODEL BUNDLE (Step 5 Freezer)")
    print("=" * 78)

    raw_df, avg_df = load_source_on_common_grid()
    dataset = load_dataset(DATA_DIR)
    scanners = dataset["scanners"]
    common_grid_cols = avg_df.columns[~avg_df.columns.isin(["scanner_id", "sample_id", "repeat_id", "reading_id", "TLC/SUM", "Starch/SUM"])].to_list()
    wvn_cols = [float(c) for c in common_grid_cols]
    common_grid_arr = np.array(wvn_cols)

    X_src = avg_df[wvn_cols].to_numpy(dtype=float)
    groups = avg_df["sample_id"].to_numpy(dtype=int)

    models = {}
    biases = {}
    review_flaggers = {}

    for target in TARGETS:
        print(f"\n--- Freezing model for target: {target} ---")
        y_src = avg_df[target].to_numpy(dtype=float)

        # 1. SNV transform source data
        snv = SNVTransformer()
        X_src_snv = snv.fit_transform(X_src)

        # 2. Select n_components using 6-fold GroupKFold on all 120 source rows
        from sklearn.model_selection import GroupKFold
        n_comp = select_n_components(
            X_src_snv, y_src, groups, n_inner_folds=5, n_range=(1, 15)
        )
        # Use same n_components for both targets
        shared_n_comp = n_comp
        print(f"  Selected n_components (all source data): {n_comp}")

        # 3. Fit final PLS model on all 120 source rows
        pls = PLSRegression(n_components=n_comp)
        pls.fit(X_src_snv, y_src)
        models[target] = pls

        # 4. Kennard-Stone standard selection (k=6) on mean SNV spectra across 5 source scanners
        sample_mean_snv = {}
        for sid in set(groups.tolist()):
            mask = groups == sid
            sample_mean_snv[int(sid)] = X_src_snv[mask].mean(axis=0)

        sample_ids_sorted = sorted(sample_mean_snv.keys())
        mean_snv_matrix = np.array([sample_mean_snv[s] for s in sample_ids_sorted])
        selected_indices = kennard_stone(mean_snv_matrix, N_STANDARDS)
        selected_sample_ids = [int(sample_ids_sorted[i]) for i in selected_indices]
        print(f"  Kennard-Stone selected standards (k={N_STANDARDS}): {selected_sample_ids}")

        # 5. Compute paired bias for Scanner 41 and Scanner 74 using ONLY the 6 standards
        scanner_biases = {}
        for target_scanner in [TRANSFER_TEST_SCANNER, FINAL_SCANNER]:
            if target_scanner == 74:
                # Load Scanner 74 manually since it is excluded from load_scanner_on_common_grid
                payload = scanners[target_scanner]
                spectra_df = payload["spectra"]
                orig_wvn = payload["wavenumbers"]
                labeled_ids = dataset["references"].index.astype(int)
                rows = []
                for reading_id, row_series in spectra_df.iterrows():
                    sample_id, _ = decode_reading_id(int(reading_id))
                    if sample_id not in labeled_ids:
                        continue
                    orig_spectrum = row_series.to_numpy(dtype=float)
                    common_spectrum = _interpolate_spectrum_to_grid(orig_spectrum, orig_wvn, common_grid_arr)
                    rows.append({"scanner_id": target_scanner, "sample_id": sample_id, **{float(w): v for w, v in zip(common_grid_arr, common_spectrum)}})
                target_avg = pd.DataFrame(rows)
                target_avg = target_avg.groupby("sample_id").mean().reset_index()
                target_avg["scanner_id"] = target_scanner
            else:
                _, target_avg = load_scanner_on_common_grid(target_scanner)

            std_biases = []
            for std_id in selected_sample_ids:
                # mean prediction across 5 source scanners for this standard
                src_rows = avg_df[avg_df["sample_id"] == std_id]
                src_preds = []
                for _, row in src_rows.iterrows():
                    x = row[wvn_cols].to_numpy(dtype=float).reshape(1, -1)
                    src_preds.append(float(pls.predict(snv.transform(x)).ravel()[0]))
                pred_src_mean = float(np.mean(src_preds))

                # prediction on target scanner for this standard
                tgt_row = target_avg[target_avg["sample_id"] == std_id]
                if len(tgt_row) != 1:
                    raise ValueError(f"Standard {std_id} not found on scanner {target_scanner}")
                x_tgt = tgt_row.iloc[0][wvn_cols].to_numpy(dtype=float).reshape(1, -1)
                pred_tgt = float(pls.predict(snv.transform(x_tgt)).ravel()[0])

                std_biases.append(pred_tgt - pred_src_mean)

            mean_bias = float(np.mean(std_biases))
            scanner_biases[int(target_scanner)] = mean_bias
            print(f"  Bias for Scanner {target_scanner}: {mean_bias:.3f} (from {N_STANDARDS} standards)")

        # Also add source scanner 3 bias = 0.0 (reference)
        scanner_biases[3] = 0.0
        biases[target] = scanner_biases

        # 6. Fit ReviewFlagger on source SNV data & repeat spreads
        source_repeat_spreads = []
        for sid in SOURCE_SCANNERS:
            for sample_id in sorted(avg_df["sample_id"].unique()):
                sub = raw_df[
                    (raw_df["scanner_id"] == sid) & (raw_df["sample_id"] == sample_id)
                ].sort_values("repeat_id")
                if len(sub) >= 2:
                    spec = sub[wvn_cols].to_numpy(dtype=float)
                    source_repeat_spreads.append(float(np.mean(np.std(spec, axis=0, ddof=1))))

        flagger = ReviewFlagger(n_components=N_PCA_COMPONENTS, percentile=PERCENTILE)
        flagger.fit(X_src_snv, y_src, source_repeat_spreads)
        flagger.thresholds = {
            "t2": float(flagger.t2_thresh_),
            "q": float(flagger.q_thresh_),
            "repeat_spread": float(flagger.repeat_spread_thresh_),
        }
        review_flaggers[target] = flagger

    bundle = {
        "models": models,
        "biases": biases,
        "common_grid": common_grid_arr,
        "review_flagger_TLC/SUM": review_flaggers["TLC/SUM"],
        "review_flagger_Starch/SUM": review_flaggers["Starch/SUM"],
        "selected_standards": selected_sample_ids,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = ARTIFACTS_DIR / "model_bundle.joblib"
    joblib.dump(bundle, bundle_path)
    print(f"\nFrozen model bundle successfully written to {bundle_path}")
    return bundle


def run_pipeline() -> None:
    """Execute steps 1 to 5 end-to-end."""
    print("=" * 78)
    print("EXECUTING PIPELINE (Steps 1 to 5)")
    print("=" * 78)

    run_audit(DATA_DIR, verbose=False)
    print("Step 1 (Audit) complete.")

    run_calibration()
    print("Step 2 (Calibration) complete.")

    run_transfer()
    print("Step 3 (Transfer) complete.")

    run_evaluation()
    print("Step 4 (Evaluation) complete.")

    build_frozen_bundle()
    print("Step 5 (Model Freezing) complete.")

    build_reports()
    print("Step 6 & 7 (Report Generation) complete.")


if __name__ == "__main__":
    run_pipeline()
