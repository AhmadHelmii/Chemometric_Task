"""Step 5: Standalone blind inference from frozen model artifacts.

Provides a core function ``predict_single_sample`` that predicts one blind
sample on one scanner using only its 3 repeat scans, plus a CLI entrypoint
that regenerates ``outputs/predictions.csv`` from a frozen artifact bundle.

Strict scanner-74 and blind-sample isolation is observed at all times:
the bundle is built exclusively from source-scanner data plus the 6
Kennard-Stone standards, and blind spectra are never used to fit any
transformation, mean, scaling, or PCA.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ALL_SCANNERS,
    ARTIFACTS_DIR,
    DATA_DIR,
    OUTPUTS_DIR,
    TARGETS,
)
from src.data_loader import load_dataset
from src.preprocessing import SNVTransformer

BLIND_SAMPLE_IDS = [2, 4, 13, 18, 21, 27]


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------

def predict_single_sample(bundle: dict, scanner_id: int, raw_scans: np.ndarray,
                          wavenumbers: np.ndarray) -> dict:
    """Predict both targets for ONE blind sample on ONE scanner.

    Parameters
    ----------
    bundle : dict
        Frozen model bundle (see :func:`src.pipeline.build_frozen_bundle`).
        Must contain ``models``, ``biases``, ``common_grid`` and one
        ``review_flagger_<target>`` per target.
    scanner_id : int
        Scanner the 3 scans were measured on.
    raw_scans : np.ndarray of shape (3, n_channels)
        The 3 repeat scans of the single sample, raw reflectance on the
        scanner's native wavenumber grid.
    wavenumbers : np.ndarray of shape (n_channels,)
        Native wavenumber grid (cm^-1) of ``raw_scans``.

    Returns
    -------
    dict with keys: scanner_id, TLC/SUM, Starch/SUM, review, review_reasons,
    repeat_spread, diagnostics.
    """
    common_grid = np.asarray(bundle["common_grid"], dtype=float)
    raw_scans = np.asarray(raw_scans, dtype=float)
    wavenumbers = np.asarray(wavenumbers, dtype=float)

    # ---- (a) strict input validation -------------------------------------
    if raw_scans.ndim != 2:
        raise ValueError(
            "raw_scans must be 2D (n_repeats, n_channels); got ndim="
            f"{raw_scans.ndim} with shape {raw_scans.shape}"
        )
    if raw_scans.shape[0] != 3:
        raise ValueError(
            "raw_scans must contain exactly 3 repeat scans; got "
            f"{raw_scans.shape[0]}"
        )
    n_channels = raw_scans.shape[1]
    if len(wavenumbers) != n_channels:
        raise ValueError(
            "Wavenumber grid length "
            f"({len(wavenumbers)}) does not match number of spectrum "
            f"channels ({n_channels})."
        )
    if np.isnan(raw_scans).any() or np.isinf(raw_scans).any():
        raise ValueError("raw_scans contains NaN or infinite values.")
    if np.isnan(wavenumbers).any() or np.isinf(wavenumbers).any():
        raise ValueError("wavenumbers contains NaN or infinite values.")
    # The scanner grid must cover the expected instrument (common) range so
    # interpolation never has to extrapolate.
    if (wavenumbers.min() > common_grid.min()
            or wavenumbers.max() < common_grid.max()):
        raise ValueError(
            "Wavenumber grid "
            f"[{wavenumbers.min():.2f}, {wavenumbers.max():.2f}] cm^-1 does "
            "not cover the expected instrument range "
            f"[{common_grid.min():.2f}, {common_grid.max():.2f}] cm^-1."
        )

    # ---- (b) interpolate each of the 3 scans onto the common grid --------
    interpolated = np.vstack([
        np.interp(common_grid, wavenumbers, raw_scans[i])
        for i in range(raw_scans.shape[0])
    ])  # (3, n_common)

    # ---- (c) order-invariant repeat spread + averaged spectrum -----------
    repeat_spread = float(np.mean(np.std(interpolated, axis=0, ddof=1)))
    avg_spectrum = interpolated.mean(axis=0)  # (n_common,)

    # ---- (d) SNV on the single averaged spectrum -------------------------
    snv = SNVTransformer()
    snv_avg = snv.fit_transform(avg_spectrum.reshape(1, -1)).ravel()  # (n_common,)

    # ---- (e) predict both targets, subtract scanner bias -----------------
    results = {}
    for target in TARGETS:
        model = bundle["models"][target]
        bias = float(bundle["biases"][target].get(int(scanner_id), 0.0))
        pred = float(model.predict(snv_avg.reshape(1, -1)).ravel()[0]) - bias
        results[target] = pred

    # ---- (f) review flagger on (spread, snv_avg, pred_tlc, pred_starch) --
    any_flag = False
    reasons: list[str] = []
    diagnostics: dict = {
        "scanner_id": int(scanner_id),
        "repeat_spread": repeat_spread,
    }
    for target in TARGETS:
        flagger = bundle[f"review_flagger_{target}"]
        flag_res = flagger.transform(
            snv_avg.reshape(1, -1),
            y_pred=np.array([results[target]]),
            repeat_spreads=np.array([repeat_spread]),
        )
        flagged = bool(flag_res["any_flag"][0])
        if flagged:
            any_flag = True
            t2 = float(flag_res["t2"][0])
            q = float(flag_res["q"][0])
            thr = flag_res["thresholds"]
            parts = []
            if flag_res["flag_t2"][0]:
                parts.append(f"T^2={t2:.3f}>{thr['t2']:.3f}")
            if flag_res["flag_q"][0]:
                parts.append(f"Q={q:.3f}>{thr['q']:.3f}")
            if flag_res["flag_repeat_spread"][0]:
                parts.append(
                    f"repeat_spread={repeat_spread:.5f}>{thr['repeat_spread']:.5f}"
                )
            if flag_res["flag_out_of_range"][0]:
                parts.append("out_of_range")
            reasons.append(
                f"{target}: " + (", ".join(parts) if parts else "flagged")
            )
        diagnostics[f"t2_{target}"] = float(flag_res["t2"][0])
        diagnostics[f"q_{target}"] = float(flag_res["q"][0])
        diagnostics[f"flag_{target}"] = flagged

    review = 1 if any_flag else 0

    return {
        "scanner_id": int(scanner_id),
        "TLC/SUM": float(results["TLC/SUM"]),
        "Starch/SUM": float(results["Starch/SUM"]),
        "review": int(review),
        "review_reasons": reasons,
        "repeat_spread": repeat_spread,
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def _blind_scans_for(scanner_id: int, sample_id: int, blind: pd.DataFrame,
                     scanners: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw_scans (3, n_channels), wavenumbers) for one blind sample."""
    import pandas as pd  # noqa: F401  (type hint uses pd)
    sub = blind[
        (blind["scanner_id"] == scanner_id) & (blind["sample_id"] == sample_id)
    ].sort_values("repeat_id")
    if len(sub) != 3:
        raise ValueError(
            f"Scanner {scanner_id}, blind sample {sample_id}: expected 3 "
            f"repeat scans, found {len(sub)}"
        )
    payload = scanners[scanner_id]
    raw_scans = np.vstack(sub["spectra"].to_list())
    return raw_scans, payload["wavenumbers"].astype(float)


def run_cli(artifacts_dir: Path = ARTIFACTS_DIR, data_dir: Path = DATA_DIR,
            output: Path = OUTPUTS_DIR / "predictions.csv") -> None:
    """Load the frozen bundle and predict all blind samples → predictions.csv."""
    artifacts_dir = Path(artifacts_dir)
    data_dir = Path(data_dir)
    output = Path(output)

    bundle_path = artifacts_dir / "model_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Frozen bundle not found: {bundle_path}")
    bundle = joblib.load(bundle_path)

    dataset = load_dataset(data_dir)
    blind = dataset["blind"]
    scanners = dataset["scanners"]

    rows: list[dict] = []
    diagnostics_rows: list[dict] = []
    for scanner_id in ALL_SCANNERS:
        for sample_id in BLIND_SAMPLE_IDS:
            raw_scans, wavenumbers = _blind_scans_for(
                int(scanner_id), int(sample_id), blind, scanners
            )
            res = predict_single_sample(bundle, int(scanner_id), raw_scans, wavenumbers)
            res["sample_id"] = int(sample_id)
            rows.append({
                "scanner_id": int(scanner_id),
                "sample_id": int(sample_id),
                "TLC/SUM": float(res["TLC/SUM"]),
                "Starch/SUM": float(res["Starch/SUM"]),
                "review": int(res["review"]),
            })
            d = {
                "scanner_id": int(scanner_id),
                "sample_id": int(sample_id),
                "TLC/SUM": float(res["TLC/SUM"]),
                "Starch/SUM": float(res["Starch/SUM"]),
                "review": int(res["review"]),
                "repeat_spread": res["repeat_spread"],
                "review_reasons": "; ".join(res["review_reasons"]),
            }
            d.update(res["diagnostics"])
            diagnostics_rows.append(d)

    rows.sort(key=lambda r: (r["scanner_id"], r["sample_id"]))

    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["scanner_id", "sample_id", "TLC/SUM", "Starch/SUM", "review"]
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    diag_path = output.with_name("blind_diagnostics.json")
    with open(diag_path, "w") as f:
        json.dump({"diagnostics": diagnostics_rows}, f, indent=2, default=float)

    n_flagged = sum(r["review"] for r in rows)
    print(f"Wrote {len(rows)} predictions to {output} ({n_flagged} flagged for review)")
    print(f"Wrote blind diagnostics to {diag_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone blind inference from frozen model artifacts."
    )
    parser.add_argument("--artifacts", default=str(ARTIFACTS_DIR),
                        help="Directory containing model_bundle.joblib")
    parser.add_argument("--data-dir", default=str(DATA_DIR),
                        help="Directory containing the scanner CSVs and references")
    parser.add_argument("--output", default=str(OUTPUTS_DIR / "predictions.csv"),
                        help="Path to write predictions.csv")
    args = parser.parse_args()
    run_cli(Path(args.artifacts), Path(args.data_dir), Path(args.output))


if __name__ == "__main__":
    main()
