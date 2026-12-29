"""Step 3: Calibration transfer to Scanner 41."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold

from src.config import DATA_DIR, OUTPUTS_DIR, RANDOM_SEED, SOURCE_SCANNERS, TRANSFER_TEST_SCANNER, FINAL_SCANNER, TARGETS
from src.data_loader import load_source_on_common_grid, load_scanner_on_common_grid, load_dataset, decode_reading_id
from src.preprocessing import SNVTransformer
from src.calibration import (
    rmsep,
    mae as calc_mae,
    mean_signed_error,
    select_n_components,
    _wavenumber_columns,
)

SEED = RANDOM_SEED
N_FEATURES = 257
N_OUTER_FOLDS = 6
N_INNER_FOLDS = 5
N_STANDARDS = 6


def kennard_stone(X: np.ndarray, k: int) -> np.ndarray:
    """Kennard-Stone algorithm to select k representative samples from X.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Feature matrix where each row is a sample.
    k : int
        Number of samples to select (k <= n_samples).

    Returns
    -------
    np.ndarray of shape (k,) - indices of the selected samples in ascending order.
    """
    n_samples, _ = X.shape
    if k >= n_samples:
        return np.arange(n_samples)

    # Compute pairwise Euclidean distances
    X2 = np.sum(X ** 2, axis=1, keepdims=True)  # (n, 1) ||X[i]||^2
    cross = X @ X.T  # (n, n)
    dists2 = X2 + X2.T - 2 * cross  # squared distances
    dists2 = np.clip(dists2, 0, None)  # avoid tiny negative from float roundoff
    dists = np.sqrt(dists2)

    # Initialize: pick the pair with maximum distance
    i, j = np.unravel_index(np.argmax(dists2), dists2.shape)
    selected = {i, j}

    remaining = set(range(n_samples)) - selected

    while len(selected) < k and remaining:
        # For each remaining sample, compute distance to nearest selected sample
        min_dists = {}
        for idx in remaining:
            min_d = min(dists[idx, s] for s in selected)
            min_dists[idx] = min_d

        # Select the sample with the maximum minimum distance
        worst = max(min_dists, key=min_dists.get)
        selected.add(worst)
        remaining.remove(worst)

    return np.array(sorted(selected))


def run_transfer(
    n_outer_folds: int = N_OUTER_FOLDS,
    n_inner_folds: int = N_INNER_FOLDS,
    n_standards: int = N_STANDARDS,
) -> dict:
    """Run calibration transfer to Scanner 41.

    Full pipeline:
      - 6-fold grouped CV on the 24 labeled samples (same GroupKFold as calibration.py)
      - Inside each fold: fit SNV+PLS with inner 5-fold CV for n_components (tuning on SNV data)
      - Kennard-Stone (k=6) standard selection on mean SNV spectra across 5 source scanners
      - Paired bias adjustment using the 6 standards
      - Leave-one-standard-out ablation
      - Pool held-out predictions across all folds
      - Save results to outputs/transfer_results.json

    Returns
    -------
    dict structured results including per-fold tables, biases, ablation, and pooled metrics.
    """
    print("=" * 78)
    print("STEP 3 — CALIBRATION TRANSFER TO SCANNER 41")
    print("=" * 78)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    raw_df, avg_df = load_source_on_common_grid()
    scanner41_raw, scanner41_avg = load_scanner_on_common_grid(TRANSFER_TEST_SCANNER)

    dataset = load_dataset(DATA_DIR)
    references = dataset["references"]

    # ------------------------------------------------------------------
    # Point 1: Grid & Column Alignment
    # ------------------------------------------------------------------
    wvn_src = _wavenumber_columns(avg_df)
    wvn_41 = _wavenumber_columns(scanner41_avg)
    assert wvn_src == wvn_41, "wavenumber column order mismatch between source and Scanner 41"
    assert np.allclose(
        np.asarray(wvn_41, dtype=float), np.asarray(wvn_src, dtype=float)
    ), "Scanner 41 wavenumber grid differs from source grid"
    print(
        f"Grid alignment OK: {len(wvn_src)} wavenumber columns, "
        f"[{wvn_src[0]:.4f} .. {wvn_src[-1]:.4f}] cm^-1, identical for source and Scanner 41"
    )
    assert len(scanner41_avg) == 24, f"Scanner 41 averaged frame must have 24 rows, got {len(scanner41_avg)}"

    # ------------------------------------------------------------------
    # Point 2: Sample ID Alignment — grouped splits on the 24 source samples
    # ------------------------------------------------------------------
    sample_ids = avg_df["sample_id"].to_numpy(dtype=int)
    groups = sample_ids
    folds = list(GroupKFold(n_splits=n_outer_folds).split(avg_df, avg_df["TLC/SUM"], groups))

    # Results storage
    all_results = {
        "meta": {
            "n_source_scanners": len(SOURCE_SCANNERS),
            "source_scanners": list(SOURCE_SCANNERS),
            "transfer_test_scanner": int(TRANSFER_TEST_SCANNER),
            "final_deployment_scanner": int(FINAL_SCANNER),
            "n_samples": int(avg_df["sample_id"].nunique()),
            "n_features": N_FEATURES,
            "wavenumber_range_cm1": [
                float(_wavenumber_columns(avg_df)[0]),
                float(_wavenumber_columns(avg_df)[-1]),
            ],
            "n_avg_rows": len(avg_df),
            "n_outer_folds": n_outer_folds,
            "n_inner_folds": n_inner_folds,
            "n_standards": n_standards,
            "random_seed": SEED,
        },
        "fold_results": [],
        "pooled_predictions": {
            "TLC/SUM": {
                "scanner_3_oof": {"y_true": [], "pred": []},
                "scanner_41_uncorrected_oof": {"y_true": [], "pred": []},
                "scanner_41_corrected_oof": {"y_true": [], "pred": []},
            },
            "Starch/SUM": {
                "scanner_3_oof": {"y_true": [], "pred": []},
                "scanner_41_uncorrected_oof": {"y_true": [], "pred": []},
                "scanner_41_corrected_oof": {"y_true": [], "pred": []},
            },
        },
        "biases": {"TLC/SUM": [], "Starch/SUM": []},
        "ablation_per_fold": [],
    }

    # ------------------------------------------------------------------
    # Outer loop: 6-fold GroupKFold
    # ------------------------------------------------------------------
    for fold_idx, (tr, te) in enumerate(folds):
        print(f"\n{'=' * 78}")
        print(f"Fold {fold_idx + 1}/{n_outer_folds}")
        print(f"{'=' * 78}")

        # Unique sample ids in train/val for this fold
        train_sample_ids = sorted(set(sample_ids[tr].tolist()))
        val_sample_ids = sorted(set(sample_ids[te].tolist()))
        # Point 2: strict sample_id alignment
        assert len(val_sample_ids) == 4, f"Fold {fold_idx+1}: expected 4 val ids, got {len(val_sample_ids)}"
        assert set(train_sample_ids).isdisjoint(
            set(val_sample_ids)
        ), f"Fold {fold_idx+1}: train/val sample_id overlap {set(train_sample_ids) & set(val_sample_ids)}"
        print(f"  Train sample_ids: {train_sample_ids}")
        print(f"  Val   sample_ids: {val_sample_ids}")

        # ------------------------------------------------------------------
        # Split data for this fold (using avg_df: 120 rows, 24 samples × 5 scanners)
        # ------------------------------------------------------------------
        avg_tr = avg_df[avg_df["sample_id"].isin(train_sample_ids)].copy()
        avg_te = avg_df[avg_df["sample_id"].isin(val_sample_ids)].copy()

        # ------------------------------------------------------------------
        # For each target, fit SNV+PLS with inner CV for n_components
        # ------------------------------------------------------------------
        fold_biases_tlc = []
        fold_biases_starch = []

        target_results = {"TLC/SUM": {}, "Starch/SUM": {}}

        for target in TARGETS:
            print(f"\n  Target: {target}")

            y_tr = avg_tr[target].to_numpy(dtype=float)
            X_tr = avg_tr[_wavenumber_columns(avg_tr)].to_numpy(dtype=float)
            groups_tr = avg_tr["sample_id"].to_numpy(dtype=int)

            # SNV preprocessing fitted on the training fold only
            snv = SNVTransformer()
            X_tr_snv = snv.fit_transform(X_tr)

            # Point 3: select n_components on SNV-transformed training data
            # (the same preprocessed data the PLS model is fit on)
            n_components = select_n_components(
                X_tr_snv, y_tr, groups_tr, n_inner_folds=n_inner_folds, n_range=(1, 15)
            )
            print(f"    Selected n_components = {n_components}")

            # Fit final PLS on all training data with selected n_components
            pls = PLSRegression(n_components=n_components)
            pls.fit(X_tr_snv, y_tr)

            # ------------------------------------------------------------------
            # Kennard-Stone standard selection on mean SNV spectra across 5 source scanners
            # ------------------------------------------------------------------
            # For each training sample, compute the mean SNV spectrum across its 5 scanner rows
            sample_mean_snv = {}
            for sid in sorted(set(groups_tr.tolist())):
                mask = groups_tr == sid
                rows_for_sample = X_tr_snv[mask]  # 5 rows (one per scanner)
                sample_mean_snv[int(sid)] = rows_for_sample.mean(axis=0)  # (257,)

            sample_ids_sorted = sorted(sample_mean_snv.keys())
            mean_snv_matrix = np.zeros((len(sample_ids_sorted), N_FEATURES))
            for idx, sid in enumerate(sample_ids_sorted):
                mean_snv_matrix[idx] = sample_mean_snv[sid]

            selected_indices = kennard_stone(mean_snv_matrix, n_standards)
            selected_sample_ids = [int(sample_ids_sorted[i]) for i in selected_indices]
            print(
                f"    Kennard-Stone selected standard sample_ids (ranks 1..{n_standards}): "
                f"{selected_sample_ids}"
            )

            # ------------------------------------------------------------------
            # Compute bias from the 6 selected standards (Point 4: exact formula)
            # ------------------------------------------------------------------
            biases_std = []
            diffs_std = []

            for std_rank, std_sample_id in enumerate(selected_sample_ids, start=1):
                # pred_src_mean: mean prediction across the 5 source scanners
                std_src_rows = avg_tr[avg_tr["sample_id"] == std_sample_id]
                assert len(std_src_rows) == len(SOURCE_SCANNERS), (
                    f"Standard {std_sample_id}: expected {len(SOURCE_SCANNERS)} source-scanner rows, got {len(std_src_rows)}"
                )
                src_preds = []
                for _, row in std_src_rows.iterrows():
                    x = row[_wavenumber_columns(avg_tr)].to_numpy(dtype=float).reshape(1, -1)
                    x_snv = snv.transform(x)
                    p = pls.predict(x_snv).ravel()[0]
                    src_preds.append(p)
                pred_src_mean = float(np.mean(src_preds))

                # pred_41: prediction on Scanner 41 (averaged row, indexed by sample_id)
                std_41_rows = scanner41_avg[scanner41_avg["sample_id"] == std_sample_id]
                assert len(std_41_rows) == 1, (
                    f"Standard {std_sample_id}: expected 1 Scanner 41 row, got {len(std_41_rows)}"
                )
                row = std_41_rows.iloc[0]
                x = row[_wavenumber_columns(scanner41_avg)].to_numpy(dtype=float).reshape(1, -1)
                x_snv = snv.transform(x)
                pred_41 = float(pls.predict(x_snv).ravel()[0])

                bias_i = pred_41 - pred_src_mean
                biases_std.append(bias_i)
                diffs_std.append(bias_i)
                print(
                    f"    Standard rank {std_rank} (sample {std_sample_id}): "
                    f"pred_src_mean={pred_src_mean:.3f}, pred_41={pred_41:.3f}, bias_i={bias_i:.3f}"
                )

            overall_bias = float(np.mean(biases_std)) if biases_std else float("nan")

            if target == "TLC/SUM":
                fold_biases_tlc.append(overall_bias)
            else:
                fold_biases_starch.append(overall_bias)

            target_results[target]["selected_standards"] = selected_sample_ids
            target_results[target]["diffs"] = [float(b) for b in diffs_std]
            target_results[target]["biases_std"] = [float(b) for b in biases_std]
            target_results[target]["overall_bias"] = overall_bias
            target_results[target]["n_components"] = int(n_components)
            print(
                f"    Overall bias (mean of {n_standards} standard biases): {overall_bias:.3f}"
            )

            # ------------------------------------------------------------------
            # Predict on held-out validation samples from Scanner 41
            # ------------------------------------------------------------------
            sample_results = []

            for held_sample_id in val_sample_ids:
                ref_val = float(references.loc[int(held_sample_id), target])

                # a) Scanner 3 (source reference) prediction: held-out sample's Scanner 3 spectrum
                src3_rows = avg_te[(avg_te["sample_id"] == held_sample_id) & (avg_te["scanner_id"] == 3)]
                assert len(src3_rows) == 1, (
                    f"Held-out sample {held_sample_id}: expected 1 Scanner 3 row, got {len(src3_rows)}"
                )
                row = src3_rows.iloc[0]
                x = row[_wavenumber_columns(avg_te)].to_numpy(dtype=float).reshape(1, -1)
                x_snv = snv.transform(x)
                pred_s3 = float(pls.predict(x_snv).ravel()[0])

                # b/c) Scanner 41 uncorrected and bias-corrected predictions
                std_41_rows = scanner41_avg[scanner41_avg["sample_id"] == held_sample_id]
                assert len(std_41_rows) == 1, (
                    f"Held-out sample {held_sample_id}: expected 1 Scanner 41 row, got {len(std_41_rows)}"
                )
                row_41 = std_41_rows.iloc[0]
                x = row_41[_wavenumber_columns(scanner41_avg)].to_numpy(dtype=float).reshape(1, -1)
                x_snv = snv.transform(x)
                p_unc = float(pls.predict(x_snv).ravel()[0])
                p_corr = p_unc - overall_bias

                # Store for pooled metrics (Point 5: equal weight per held-out sample)
                all_results["pooled_predictions"][target]["scanner_3_oof"]["y_true"].append(ref_val)
                all_results["pooled_predictions"][target]["scanner_3_oof"]["pred"].append(pred_s3)
                all_results["pooled_predictions"][target]["scanner_41_uncorrected_oof"]["y_true"].append(ref_val)
                all_results["pooled_predictions"][target]["scanner_41_uncorrected_oof"]["pred"].append(p_unc)
                all_results["pooled_predictions"][target]["scanner_41_corrected_oof"]["y_true"].append(ref_val)
                all_results["pooled_predictions"][target]["scanner_41_corrected_oof"]["pred"].append(p_corr)

                sample_result = {
                    "sample_id": int(held_sample_id),
                    "y_true": ref_val,
                    "pred_s3": pred_s3,
                    "pred_41_uncorrected": p_unc,
                    "pred_41_corrected": p_corr,
                    "n_repeats": 1,
                }
                sample_results.append(sample_result)

                print(
                    f"      Sample {held_sample_id}: ref={ref_val:.3f}, "
                    f"S3={pred_s3:.3f}, 41u={p_unc:.3f}, 41c={p_corr:.3f}"
                )

            target_results[target]["sample_results"] = sample_results
            print(f"    Held-out samples: {len(sample_results)}")

        target_results["fold_idx"] = fold_idx
        target_results["train_sample_ids"] = train_sample_ids
        target_results["val_sample_ids"] = val_sample_ids
        target_results["n_train"] = len(train_sample_ids)
        target_results["n_val"] = len(val_sample_ids)
        all_results["fold_results"].append(target_results)

        # Populate top-level per-target bias arrays (Point 5: no empty arrays)
        all_results["biases"]["TLC/SUM"].append(
            float(target_results["TLC/SUM"]["overall_bias"])
        )
        all_results["biases"]["Starch/SUM"].append(
            float(target_results["Starch/SUM"]["overall_bias"])
        )

        print(
            f"    Biases TLC/SUM: {[f'{b:.3f}' for b in fold_biases_tlc]}"
        )
        print(
            f"    Biases Starch/SUM: {[f'{b:.3f}' for b in fold_biases_starch]}"
        )

        # ------------------------------------------------------------------
        # Leave-one-standard-out ablation
        # ------------------------------------------------------------------
        print(f"    Leave-one-standard-out ablation...")
        for target in TARGETS:
            biases_std = target_results[target]["biases_std"]
            bias_original = np.mean(biases_std) if biases_std else np.nan

            for drop_rank in range(1, n_standards + 1):
                # Drop standard at this rank, re-estimate bias from remaining per-standard biases
                remaining_biases = [b for idx, b in enumerate(biases_std) if (idx + 1) != drop_rank]
                if len(remaining_biases) == 0:
                    continue
                bias_drop = np.mean(remaining_biases) if remaining_biases else np.nan

                for sr in target_results[target]["sample_results"]:
                    pred_41_unc = sr["pred_41_uncorrected"]
                    pred_41_corr_orig = pred_41_unc - bias_original
                    pred_41_corr_dropped = pred_41_unc - bias_drop

                    err_dropped = pred_41_corr_dropped - sr["y_true"]
                    err_original = pred_41_corr_orig - sr["y_true"]

                    all_results["ablation_per_fold"].append(
                        {
                            "fold": fold_idx + 1,
                            "target": target,
                            "drop_rank": drop_rank,
                            "sample_id": sr["sample_id"],
                            "ref": sr["y_true"],
                            "err_original": float(err_original),
                            "err_dropped": float(err_dropped),
                        }
                    )

    # ------------------------------------------------------------------
    # After all folds: compute pooled metrics
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("POOLED METRICS ACROSS ALL FOLDS")
    print("=" * 78)

    pooled_summary = {}
    for target in TARGETS:
        print(f"\n--- {target} ---")

        for key_name, pred_key in [
            ("scanner_41_uncorrected_oof", "scanner_41_uncorrected_oof"),
            ("scanner_41_corrected_oof", "scanner_41_corrected_oof"),
            ("scanner_3_oof", "scanner_3_oof"),
        ]:
            y_true = np.asarray(
                all_results["pooled_predictions"][target][pred_key]["y_true"], dtype=float
            )
            y_pred = np.asarray(
                all_results["pooled_predictions"][target][pred_key]["pred"], dtype=float
            )

            mask = ~(np.isnan(y_true) | np.isnan(y_pred))
            y_true_clean = y_true[mask]
            y_pred_clean = y_pred[mask]

            n = int(len(y_true_clean))
            if n > 0:
                r = rmsep(y_true_clean, y_pred_clean)
                m = calc_mae(y_true_clean, y_pred_clean)
                se = mean_signed_error(y_true_clean, y_pred_clean)
                pooled_results_key = {
                    "rmsep": round(r, 3),
                    "mae": round(m, 3),
                    "mean_signed_error": round(se, 3),
                    "n_samples": n,
                }
            else:
                pooled_results_key = {
                    "rmsep": float("nan"),
                    "mae": float("nan"),
                    "mean_signed_error": float("nan"),
                    "n_samples": 0,
                }

            label_map = {
                "scanner_41_uncorrected_oof": "Scanner 41 uncorrected",
                "scanner_41_corrected_oof": "Scanner 41 corrected",
                "scanner_3_oof": "Scanner 3 (source reference)",
            }
            print(
                f"  {label_map[key_name]}: RMSEP={pooled_results_key['rmsep']}, "
                f"MAE={pooled_results_key['mae']}, "
                f"Mean Signed Error={pooled_results_key['mean_signed_error']}, "
                f"n={pooled_results_key['n_samples']}"
            )

            pooled_summary[target] = pooled_summary.get(target, {})
            pooled_summary[target][label_map[key_name]] = pooled_results_key

        # Ablation summary
        print(f"  Ablation (leave-one-standard-out):")
        for drop_rank in range(1, n_standards + 1):
            errs_dropped = []
            errs_original = []
            for entry in all_results["ablation_per_fold"]:
                if entry["drop_rank"] == drop_rank and entry["target"] == target:
                    errs_dropped.append(entry["err_dropped"])
                    errs_original.append(entry["err_original"])

            if errs_dropped:
                mae_dropped = calc_mae(np.array(errs_dropped), np.zeros(len(errs_dropped)))
                mae_original = calc_mae(np.array(errs_original), np.zeros(len(errs_original)))
                mse_signed_dropped = float(np.mean(errs_dropped))
                mse_signed_original = float(np.mean(errs_original))
                n_abl = len(errs_dropped)
                print(
                    f"    Drop rank {drop_rank}: MAE dropped={mae_dropped:.3f}, "
                    f"MAE original={mae_original:.3f}, "
                    f"MSE signed dropped={mse_signed_dropped:.3f}, "
                    f"MSE signed original={mse_signed_original:.3f}, "
                    f"n={n_abl}"
                )
            else:
                print(f"    Drop rank {drop_rank}: no data")

    # ------------------------------------------------------------------
    # Save results to JSON
    # ------------------------------------------------------------------
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(OUTPUTS_DIR) / "transfer_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=float)

    print(f"\nResults written to {out_path}")

    return all_results


if __name__ == "__main__":
    results = run_transfer()
    print("\n" + "=" * 78)
    print("TRANSFER COMPLETE")
    print("=" * 78)
