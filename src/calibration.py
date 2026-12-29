"""Step 2: Grouped CV, baseline vs PLS, preprocessing comparison, and leakage diagnostic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold, KFold

from .config import DATA_DIR, OUTPUTS_DIR, RANDOM_SEED, SOURCE_SCANNERS
from .data_loader import load_source_on_common_grid
from .preprocessing import SNVTransformer

SEED = RANDOM_SEED
TARGETS = ("TLC/SUM", "Starch/SUM")
META_COLS = {"scanner_id", "sample_id", "repeat_id", "reading_id", "TLC/SUM", "Starch/SUM"}
N_FEATURES = 257


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def rmsep(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error of prediction."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    return float(mean_absolute_error(y_true, y_pred))


def mean_signed_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean signed error = mean(pred - ref)."""
    return float(np.mean(y_pred - y_true))


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _wavenumber_columns(df: pd.DataFrame) -> list[float]:
    """Return the 257 aligned wavenumber columns, in ascending cm^-1 order."""
    cols = [c for c in df.columns if c not in META_COLS and isinstance(c, float)]
    if len(cols) != N_FEATURES:
        raise ValueError(f"Expected {N_FEATURES} wavenumber columns, found {len(cols)}")
    return sorted(cols)


def _feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, groups, scanner_ids, wavenumber columns).

    X contains ONLY the 257 aligned wavenumber columns — never sample_id,
    scanner_id, repeat_id, reading_id, or the target columns.
    """
    wvn_cols = _wavenumber_columns(df)
    X = df[wvn_cols].to_numpy(dtype=float)
    groups = df["sample_id"].to_numpy(dtype=int)
    scanner_ids = df["scanner_id"].to_numpy(dtype=int)
    return X, groups, scanner_ids, wvn_cols


# ---------------------------------------------------------------------------
# Inner grouped CV for n_components
# ---------------------------------------------------------------------------

def select_n_components(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_inner_folds: int = 5,
    n_range: Tuple[int, int] = (1, 15),
) -> int:
    """Choose n_components with the lowest pooled inner-CV RMSEP."""
    min_n, max_n = n_range
    inner = list(GroupKFold(n_splits=n_inner_folds).split(X, y, groups))

    pooled_rmseps = {}
    for n in range(min_n, max_n + 1):
        preds = []
        trues = []
        for tr, te in inner:
            pls = PLSRegression(n_components=n)
            pls.fit(X[tr], y[tr])
            preds.append(pls.predict(X[te]).ravel())
            trues.append(y[te])
        y_oof = np.concatenate(trues)
        pred_oof = np.concatenate(preds)
        pooled_rmseps[n] = rmsep(y_oof, pred_oof)

    best_n = min(pooled_rmseps, key=lambda n: pooled_rmseps[n])
    return best_n


def _fit_predict_pls(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    groups_train: np.ndarray,
    n_inner_folds: int,
    n_range: Tuple[int, int],
) -> tuple[np.ndarray, int]:
    """Select n_components on the training fold, refit, predict the test fold."""
    n_components = select_n_components(X_train, y_train, groups_train, n_inner_folds, n_range)
    pls = PLSRegression(n_components=n_components)
    pls.fit(X_train, y_train)
    return pls.predict(X_test).ravel(), n_components


# ---------------------------------------------------------------------------
# Sanity checks on the loader output
# ---------------------------------------------------------------------------

def check_source_frames(raw_df: pd.DataFrame, avg_df: pd.DataFrame) -> None:
    """Assert the loader returned exactly the source-only data (no leakage)."""
    expected_scanners = set(SOURCE_SCANNERS)
    for name, df in (("source_raw_df", raw_df), ("source_avg_df", avg_df)):
        present = set(df["scanner_id"].unique().tolist())
        assert present == expected_scanners, f"{name}: unexpected scanners {present ^ expected_scanners}"
        assert 41 not in present and 74 not in present, f"{name}: contains scanner 41/74"
        assert df["sample_id"].nunique() == 24, f"{name}: expected 24 samples, got {df['sample_id'].nunique()}"
        assert not df[[*META_COLS & set(df.columns)]].isna().any().any(), f"{name}: NaN in metadata/targets"
        assert df["TLC/SUM"].notna().all() and df["Starch/SUM"].notna().all(), f"{name}: unlabeled rows present"

    assert len(raw_df) == 360, f"source_raw_df: expected 360 rows, got {len(raw_df)}"
    assert len(avg_df) == 120, f"source_avg_df: expected 120 rows, got {len(avg_df)}"

    # No blind samples: every sample id must have reference values
    labeled_ids = set(raw_df["sample_id"].unique().tolist())
    avg_ids = set(avg_df["sample_id"].unique().tolist())
    assert labeled_ids == avg_ids, "source_raw_df and source_avg_df cover different samples"
    assert len(labeled_ids) == 24


# ---------------------------------------------------------------------------
# Calibration on the 120-row averaged spectra
# ---------------------------------------------------------------------------

def calibrate_on_averages(
    target: str,
    avg_df: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    groups: np.ndarray,
    n_inner_folds: int = 5,
    n_range: Tuple[int, int] = (1, 15),
) -> dict:
    """Evaluate Training Mean, Raw PLS and SNV+PLS on the shared grouped folds.

    Metrics are computed on the POOLED out-of-fold predictions across all
    folds (each held-out sample counted exactly once), not as averages of
    per-fold metrics.
    """
    X = avg_df[_wavenumber_columns(avg_df)].to_numpy(dtype=float)
    y = avg_df[target].to_numpy(dtype=float)
    scanner_ids = avg_df["scanner_id"].to_numpy(dtype=int)

    rows = []
    oof = {
        "scanner_id": [],
        "sample_id": [],
        "y_true": [],
        "fold": [],
        "pred_training_mean": [],
        "pred_raw_pls": [],
        "pred_snv_pls": [],
    }
    for fold, (tr, te) in enumerate(folds):
        train_ids = set(groups[tr].tolist())
        val_ids = set(groups[te].tolist())
        assert train_ids.isdisjoint(val_ids), f"Fold {fold}: sample_id leakage {train_ids & val_ids}"
        print(f"  Fold {fold}: train_sample_ids={sorted(train_ids)}")
        print(f"           val_sample_ids={sorted(val_ids)}  (overlap: none)")

        X_tr, X_te = X[tr], X[te]
        y_tr, y_te = y[tr], y[te]

        # (a) Training Mean baseline fitted on the training fold only
        train_mean = float(np.mean(y_tr))
        pred_mean = np.full_like(y_te, train_mean)

        # (b) Raw PLS
        pred_raw, n_raw = _fit_predict_pls(X_tr, y_tr, X_te, groups[tr], n_inner_folds, n_range)

        # (c) SNV + PLS (SNV needs no fitting, but it is applied per-spectrum
        #     using only that spectrum, so there is no cross-fold information flow)
        snv = SNVTransformer()
        pred_snv, n_snv = _fit_predict_pls(
            snv.fit_transform(X_tr), y_tr, snv.transform(X_te), groups[tr], n_inner_folds, n_range
        )

        row = {"fold": fold, "n_train": len(tr), "n_val": len(te)}
        for name, pred, n_comp in (
            ("training_mean", pred_mean, None),
            ("raw_pls", pred_raw, n_raw),
            ("snv_pls", pred_snv, n_snv),
        ):
            row[f"{name}_rmsep"] = rmsep(y_te, pred)
            row[f"{name}_mae"] = mae(y_te, pred)
            row[f"{name}_mse_signed"] = mean_signed_error(y_te, pred)
            row[f"{name}_n_components"] = n_comp
        rows.append(row)
        print(
            f"           RMSEP  mean={row['training_mean_rmsep']:.3f}  raw={row['raw_pls_rmsep']:.3f}  "
            f"snv={row['snv_pls_rmsep']:.3f}   |   n_comp raw={n_raw} snv={n_snv}"
        )

        # accumulate per-row out-of-fold records for pooled metrics
        oof["scanner_id"].extend(scanner_ids[te].tolist())
        oof["sample_id"].extend(groups[te].tolist())
        oof["y_true"].extend(y_te.tolist())
        oof["fold"].extend([fold] * len(te))
        oof["pred_training_mean"].extend(pred_mean.tolist())
        oof["pred_raw_pls"].extend(pred_raw.tolist())
        oof["pred_snv_pls"].extend(pred_snv.tolist())

    y_oof = np.asarray(oof["y_true"], dtype=float)
    pooled = {}
    for name, key in (
        ("training_mean", "pred_training_mean"),
        ("raw_pls", "pred_raw_pls"),
        ("snv_pls", "pred_snv_pls"),
    ):
        pred_oof = np.asarray(oof[key], dtype=float)
        pooled[name] = {
            "rmsep_pooled": rmsep(y_oof, pred_oof),
            "mae_pooled": mae(y_oof, pred_oof),
            "mean_signed_error_pooled": mean_signed_error(y_oof, pred_oof),
        }

    return {"target": target, "folds": rows, "oof_predictions": oof, "summary": pooled}


# ---------------------------------------------------------------------------
# Leakage diagnostic on the 360-row scan-level data
# ---------------------------------------------------------------------------

def leakage_diagnostic(
    target: str,
    raw_df: pd.DataFrame,
    n_splits: int = 6,
    n_components: int = 5,
) -> dict:
    """Compare a deliberately flawed random scan split with a proper grouped split.

    Both use the same scan-level Raw PLS model (no preprocessing, fixed
    n_components) so the only difference is the split strategy.

    Bug fix: instead of averaging per-fold RMSEPs, we collect the full
    out-of-fold predictions across all folds and compute pooled metrics on
    the concatenated arrays so each held-out sample contributes exactly once.
    """
    X = raw_df[_wavenumber_columns(raw_df)].to_numpy(dtype=float)
    y = raw_df[target].to_numpy(dtype=float)
    groups = raw_df["sample_id"].to_numpy(dtype=int)
    scanner_ids = raw_df["scanner_id"].to_numpy(dtype=int)

    n_samples = int(raw_df["sample_id"].nunique())

    def _run_folds(folds_iter, label: str) -> dict:
        """Run PLS on each fold, accumulate OOF predictions and pooled metrics."""
        preds = []
        trues = []
        shared_list = []
        fold_details = []
        for fold, (tr, te) in enumerate(folds_iter):
            pls = PLSRegression(n_components=n_components)
            pls.fit(X[tr], y[tr])
            pred = pls.predict(X[te]).ravel()
            shared = sorted(set(groups[tr].tolist()) & set(groups[te].tolist()))
            r = rmsep(y[te], pred)
            m = mae(y[te], pred)
            preds.append(pred)
            trues.append(y[te])
            shared_list.append(shared)
            fold_details.append({
                "fold": fold,
                "n_shared": len(shared),
                "n_shared_in_fold": f"{len(shared)} / {n_samples}",
                "rmsep": r,
                "mae": m,
            })
        y_oof = np.concatenate(trues)
        pred_oof = np.concatenate(preds)
        pooled = {
            "rmsep_pooled": rmsep(y_oof, pred_oof),
            "mae_pooled": mae(y_oof, pred_oof),
            "mean_signed_error_pooled": mean_signed_error(y_oof, pred_oof),
        }
        return {
            "folds": fold_details,
            "n_samples": n_samples,
            "pooled_rmsep": pooled["rmsep_pooled"],
            "pooled_mae": pooled["mae_pooled"],
            "pooled_mse_signed": pooled["mean_signed_error_pooled"],
            "oof": {
                "y_true": y_oof.tolist(),
                "pred": pred_oof.tolist(),
            },
        }

    # (a) Deliberately flawed: random scan split (repeats of one sample straddle folds)
    leaky_folds = _run_folds(
        KFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(X),
        "random_scan_split",
    )

    # (b) Proper: grouped split on sample_id, same number of folds
    proper_folds = _run_folds(
        GroupKFold(n_splits=n_splits).split(X, y, groups),
        "grouped_split",
    )

    print(f"\n  Leakage diagnostic [{target}] — random scan split (flawed):")
    for f in leaky_folds["folds"]:
        print(f"    Fold {f['fold']}: {f['n_shared']}/{n_samples} sample_ids shared  "
              f"RMSEP={f['rmsep']:.3f}  MAE={f['mae']:.3f}")
    print(f"    Mean shared sample_ids/fold: "
          f"{np.mean([f['n_shared'] for f in leaky_folds['folds']]):.2f} / {n_samples}")
    # printed separately since we now have pooled metrics:
    print(f"    Pooled (OOF) RMSEP={leaky_folds['pooled_rmsep']:.3f}, "
          f"pooled MAE={leaky_folds['pooled_mae']:.3f}, pooled MSE signed={leaky_folds['pooled_mse_signed']:.3f}")

    print(f"  Leakage diagnostic [{target}] — grouped split (proper):")
    for f in proper_folds["folds"]:
        print(f"    Fold {f['fold']}: {f['n_shared']}/{n_samples} sample_ids shared  "
              f"RMSEP={f['rmsep']:.3f}  MAE={f['mae']:.3f}")
    print(f"    Pooled (OOF) RMSEP={proper_folds['pooled_rmsep']:.3f}, "
          f"pooled MAE={proper_folds['pooled_mae']:.3f}, pooled MSE signed={proper_folds['pooled_mse_signed']:.3f}")

    return {
        "target": target,
        "n_components": n_components,
        "n_samples": n_samples,
        "random_scan_split": {
            "folds": leaky_folds["folds"],
            "mean_shared_sample_ids": float(np.mean([f["n_shared"] for f in leaky_folds["folds"]])),
            "pooled_rmsep": leaky_folds["pooled_rmsep"],
            "pooled_mae": leaky_folds["pooled_mae"],
            "pooled_mse_signed": leaky_folds["pooled_mse_signed"],
            "oof": leaky_folds["oof"],
        },
        "grouped_split": {
            "folds": proper_folds["folds"],
            "mean_shared_sample_ids": float(np.mean([f["n_shared"] for f in proper_folds["folds"]])),
            "pooled_rmsep": proper_folds["pooled_rmsep"],
            "pooled_mae": proper_folds["pooled_mae"],
            "pooled_mse_signed": proper_folds["pooled_mse_signed"],
            "oof": proper_folds["oof"],
        },
    }


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def _print_average_table(result: dict) -> None:
    """Print the per-fold comparison table for the averaged-spectra CV."""
    target = result["target"]
    summary = result["summary"]
    print(f"\n{'=' * 108}")
    print(f"Calibration on source_avg_df — target: {target}  (120 rows, 6 grouped folds)")
    print(f"{'=' * 108}")
    print(f"{'Fold':>4} | {'RMSEP mean':>10} {'RMSEP raw':>10} {'RMSEP snv':>10} | "
          f"{'MAE mean':>9} {'MAE raw':>9} {'MAE snv':>9} | "
          f"{'SignErr mean':>12} {'SignErr raw':>12} {'SignErr snv':>12} | {'n raw':>5} {'n snv':>5}")
    print("-" * 108)
    for r in result["folds"]:
        print(
            f"{r['fold']:>4} | "
            f"{r['training_mean_rmsep']:>10.3f} {r['raw_pls_rmsep']:>10.3f} {r['snv_pls_rmsep']:>10.3f} | "
            f"{r['training_mean_mae']:>9.3f} {r['raw_pls_mae']:>9.3f} {r['snv_pls_mae']:>9.3f} | "
            f"{r['training_mean_mse_signed']:>12.3f} {r['raw_pls_mse_signed']:>12.3f} "
            f"{r['snv_pls_mse_signed']:>12.3f} | "
            f"{str(r['raw_pls_n_components']):>5} {str(r['snv_pls_n_components']):>5}"
        )
    print("-" * 108)
    print(
        f"{'avg':>4} | "
        f"{summary['training_mean']['rmsep_pooled']:>10.3f} {summary['raw_pls']['rmsep_pooled']:>10.3f} "
        f"{summary['snv_pls']['rmsep_pooled']:>10.3f} | "
        f"{summary['training_mean']['mae_pooled']:>9.3f} {summary['raw_pls']['mae_pooled']:>9.3f} "
        f"{summary['snv_pls']['mae_pooled']:>9.3f} | "
        f"{summary['training_mean']['mean_signed_error_pooled']:>12.3f} {summary['raw_pls']['mean_signed_error_pooled']:>12.3f} "
        f"{summary['snv_pls']['mean_signed_error_pooled']:>12.3f} |"
    )
    print("(SignErr = mean signed error, mean(pred - ref); lower is better in all columns)")


def _print_leakage_table(diags: list[dict]) -> None:
    """Print the leakage diagnostic side-by-side for both targets."""
    print(f"\n{'=' * 100}")
    print("Leakage diagnostic on source_raw_df (360 scans, scan-level Raw PLS, n_components=5)")
    print(f"{'=' * 100}")
    print(f"{'Target':<12} | {'Split':<18} | {'Mean shared IDs':>15} | {'RMSEP':>8} | {'MAE':>8}")
    print("-" * 100)
    for d in diags:
        for key, label in (("random_scan_split", "Random scan (flawed)"),
                           ("grouped_split", "Grouped (proper)")):
            part = d[key]
            print(
                f"{d['target']:<12} | {label:<18} | "
                f"{part['mean_shared_sample_ids']:>8.2f} / {d['n_samples']:<4} | "
                f"{part['pooled_rmsep']:>8.3f} | {part['pooled_mae']:>8.3f}"
            )
        print("-" * 100)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_calibration(n_outer_folds: int = 6, n_inner_folds: int = 5,
                    n_range: Tuple[int, int] = (1, 15)) -> dict:
    """Run the full Step 2 calibration for both targets."""
    print("=" * 78)
    print("STEP 2 — CALIBRATION & LEAKAGE DIAGNOSTIC")
    print("=" * 78)

    raw_df, avg_df = load_source_on_common_grid()

    # ---- integrity assertions on the loader output ----
    check_source_frames(raw_df, avg_df)
    print(f"\nsource_raw_df: {len(raw_df)} rows = {raw_df['sample_id'].nunique()} samples "
          f"x {raw_df['scanner_id'].nunique()} scanners x 3 repeats  [0 blind, 0 scanner 41/74] OK")
    print(f"source_avg_df: {len(avg_df)} rows = {avg_df['sample_id'].nunique()} samples "
          f"x {avg_df['scanner_id'].nunique()} scanners  [0 blind, 0 scanner 41/74] OK")
    wvn_cols = _wavenumber_columns(avg_df)
    print(f"Feature matrix: 257 aligned wavenumber columns "
          f"[{wvn_cols[0]:.1f} .. {wvn_cols[-1]:.1f} cm^-1]; no metadata/target columns used")

    # ---- one shared set of grouped folds for both targets ----
    groups = avg_df["sample_id"].to_numpy(dtype=int)
    # GroupKFold is deterministic given the group vector, so both targets share
    # exactly the same folds.
    folds = list(GroupKFold(n_splits=n_outer_folds).split(avg_df, avg_df["TLC/SUM"], groups))

    results = {"meta": {
        "n_source_scanners": len(SOURCE_SCANNERS),
        "source_scanners": list(SOURCE_SCANNERS),
        "n_samples": int(avg_df["sample_id"].nunique()),
        "n_features": len(wvn_cols),
        "wavenumber_range_cm1": [float(wvn_cols[0]), float(wvn_cols[-1])],
        "n_avg_rows": len(avg_df),
        "n_raw_rows": len(raw_df),
        "n_outer_folds": n_outer_folds,
        "n_inner_folds": n_inner_folds,
        "n_components_range": list(n_range),
        "random_seed": SEED,
    }, "targets": {}, "leakage_diagnostics": []}

    for target in TARGETS:
        print(f"\n{'-' * 78}\nGrouped CV — {target}\n{'-' * 78}")
        res = calibrate_on_averages(target, avg_df, folds, groups, n_inner_folds, n_range)
        _print_average_table(res)
        results["targets"][target] = res

        diag = leakage_diagnostic(target, raw_df)
        results["leakage_diagnostics"].append(diag)

    _print_leakage_table(results["leakage_diagnostics"])

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(OUTPUTS_DIR) / "calibration_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nResults written to {out_path}")
    return results


if __name__ == "__main__":
    run_calibration()