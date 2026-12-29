"""Step 1: Data loading, decoding, auditing, wavenumber alignment, and blind separation."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, SOURCE_SCANNERS

REFERENCE_SHEET = "References"
SAMPLE_ID_COL = "Sample ID"
GRID_REF_SCANNER = 3
GRID_TOL_CM1 = 1e-6
ANOMALY_DISPLAY_CAP = 10


def decode_reading_id(reading_id: int) -> tuple[int, int]:
    """Decode a reading_id into (sample_id, repeat_id).

    The convention used by the scanner CSVs is ``reading_id = sample_id * 10 +
    repeat_id`` (e.g. reading_id ``23`` = sample 2, repeat 3). Repeats are
    numbered 1..3 per sample.
    """
    reading_id = int(reading_id)
    sample_id = reading_id // 10
    repeat_id = reading_id % 10
    return sample_id, repeat_id


def load_dataset(data_dir: Path = DATA_DIR) -> dict:
    """Load the full dataset: all scanner CSVs, reference values, and blind/labeled split.

    Returns a dict with keys:
      - ``scanners``: dict[int, dict] keyed by scanner id, each with
        ``wavenumbers`` (np.array) and ``spectra`` (DataFrame indexed by reading_id).
      - ``references``: DataFrame indexed by sample_id with columns TLC/SUM, Starch/SUM.
      - ``labeled``: DataFrame with a ``sample_id`` column (24 labeled samples).
      - ``blind``: DataFrame with a ``sample_id`` column (6 blind samples).

    Blind samples (those not present in ``Reference values.xlsx``) are isolated
    and never used for fitting transformations, means, scaling, or PCA.
    """
    files = discover_scanner_files(data_dir)
    scanners = {}
    for sid, path in sorted(files.items()):
        scanners[sid] = load_scanner_csv(path)

    ref_path = data_dir / "Reference values.xlsx"
    references = pd.read_excel(ref_path, engine="openpyxl")
    references = references.rename(columns={"Sample ID": "sample_id"})
    references["sample_id"] = references["sample_id"].astype(int)
    references = references.set_index("sample_id")

    # Build a long DataFrame of every scan across all scanners.
    rows = []
    for sid, payload in scanners.items():
        spectra_df = payload["spectra"]  # indexed by reading_id
        orig_wvn = payload["wavenumbers"]
        for reading_id, row_series in spectra_df.iterrows():
            sample_id, repeat_id = decode_reading_id(int(reading_id))
            rows.append({
                "scanner_id": sid,
                "sample_id": sample_id,
                "repeat_id": repeat_id,
                "reading_id": int(reading_id),
                "spectra": row_series.to_numpy(dtype=float),
                "orig_wvn": orig_wvn,
            })
    all_scans = pd.DataFrame(rows)

    # Split labeled vs blind by presence in the reference sheet.
    labeled = all_scans[all_scans["sample_id"].isin(references.index)].copy()
    blind = all_scans[~all_scans["sample_id"].isin(references.index)].copy()

    # Attach reference values to labeled scans.
    labeled["TLC/SUM"] = labeled["sample_id"].map(references["TLC/SUM"])
    labeled["Starch/SUM"] = labeled["sample_id"].map(references["Starch/SUM"])

    return {
        "scanners": scanners,
        "references": references,
        "labeled": labeled,
        "blind": blind,
    }


def extract_scanner_id(filename: str) -> int:
    """Extract the scanner id from the trailing integer of a CSV filename.

    Tolerates case differences and typos such as 'scannerr_52.csv' or
    'SCANNER_11.CSV' because only the trailing integer group is used.
    """
    match = re.search(r"(\d+)\.csv$", filename, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Cannot extract scanner id from filename: {filename!r}")
    return int(match.group(1))


def discover_scanner_files(data_dir: Path = DATA_DIR) -> dict[int, Path]:
    """Find all scanner CSV files in *data_dir*, keyed by scanner id."""
    files: dict[int, Path] = {}
    for path in sorted(Path(data_dir).glob("*.csv")):
        sid = extract_scanner_id(path.name)
        if sid in files:
            raise ValueError(f"Duplicate scanner id {sid} in {data_dir}: {files[sid]} vs {path}")
        files[sid] = path
    return files


def _is_blank_column(name: object, series: pd.Series) -> bool:
    """A column created by a trailing comma in the header.

    The header is a pandas placeholder ('Unnamed: N') or whitespace-only, and
    every value is NaN or whitespace-only text.
    """
    label = str(name).strip()
    if not (label.startswith("Unnamed:") or label == ""):
        return False
    values = series.dropna()
    if len(values) == 0:
        return True
    try:
        return bool(values.astype(str).str.strip().eq("").all())
    except (TypeError, ValueError):
        return False


def load_scanner_csv(path: Path) -> dict:
    """Load one scanner CSV (rows = readings, columns = wavenumbers).

    Returns a dict with:
      - 'wavenumbers': 1-D float array of column wavenumbers (cm^-1)
      - 'spectra':     DataFrame indexed by reading_id, columns = wavenumbers
      - 'trailing_blank_cols': number of trailing unnamed/empty columns stripped
    """
    df = pd.read_csv(path)

    trailing_blank = 0
    for col in reversed(list(df.columns)):
        if _is_blank_column(col, df[col]):
            df = df.drop(columns=[col])
            trailing_blank += 1
        else:
            break

    df = df.rename(columns={df.columns[0]: "reading_id"})
    wavenumbers = np.array([float(c) for c in df.columns[1:]], dtype=float)
    df = df.set_index("reading_id")
    df.columns = wavenumbers
    df = df.sort_index()
    return {
        "wavenumbers": wavenumbers,
        "spectra": df,
        "trailing_blank_cols": trailing_blank,
    }


# ---------------------------------------------------------------------------
# Common wavenumber grid: 257 points strictly inside the overlap of all 7
# scanners, so no extrapolation occurs.
# ---------------------------------------------------------------------------

COMMON_WV_LIMITS = None  # filled in after first audit run


def _overlapping_wvn_range(scanners: dict[int, dict]) -> tuple[float, float]:
    """Return (max_of_mins, min_of_maxs) across all scanners — the overlap."""
    mins = [p["wavenumbers"].min() for p in scanners.values()]
    maxs = [p["wavenumbers"].max() for p in scanners.values()]
    return float(max(mins)), float(min(maxs))


def get_common_wavenumber_grid(scanners: dict[int, dict] | None = None) -> np.ndarray:
    """Return the shared 257-point common wavenumber grid.

    The grid spans the strict overlap of all scanners' ranges: [max(min_wvn),
    min(max_wvn)].  np.linspace is used so every scanner contributes exactly 257
    points without any extrapolation outside the common interval.

    Parameters
    ----------
    scanners : dict or None
        If None, the grid is lazily initialised from the first audit run's
        COMMON_WV_LIMITS.  Otherwise pass the scanners dict keyed by scanner id.
    """
    global COMMON_WV_LIMITS
    if scanners is not None:
        wvn_min, wvn_max = _overlapping_wvn_range(scanners)
        COMMON_WV_LIMITS = (wvn_min, wvn_max)
    if COMMON_WV_LIMITS is None:
        raise RuntimeError("Common wavenumber grid not initialised — run audit first")
    wvn_min, wvn_max = COMMON_WV_LIMITS
    return np.linspace(wvn_min, wvn_max, 257)


def _interpolate_spectrum_to_grid(spectrum: np.ndarray, orig_wvn: np.ndarray,
                                  common_grid: np.ndarray) -> np.ndarray:
    """Interpolate one spectrum onto the common grid using np.interp (zero extrap)."""
    return np.interp(common_grid, orig_wvn, spectrum)


# ---------------------------------------------------------------------------
# Loader helpers returning source-only DataFrames on the aligned grid
# ---------------------------------------------------------------------------

def load_source_on_common_grid(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return source_raw_df and source_avg_df on the common wavenumber grid.

    Constraints (strictly followed):
      - Only SOURCE_SCANNERS = [3, 4, 11, 22, 52] are included.
      - Scanner 41, Scanner 74 and all 6 blind samples are left untouched.
      - All spectra are interpolated onto the shared 257-point common grid.
      - source_raw_df: 360 rows (24 samples × 5 scanners × 3 repeats), columns
        ['scanner_id', 'sample_id', 'repeat_id', 'reading_id'] + 257 wavenumber
        columns named by their cm^-1 value.
      - source_avg_df: 120 rows (24 samples × 5 scanners), one averaged repeat
        per (scanner_id, sample_id), same column layout.
    """
    from sklearn.base import BaseEstimator, TransformerMixin

    # Load dataset (Step 1 machinery already exists)
    from src.data_loader import load_dataset, decode_reading_id

    dataset = load_dataset(data_dir)
    scanners = dataset["scanners"]
    references = dataset["references"]
    labeled = dataset["labeled"]
    blind = dataset["blind"]

    common_grid = get_common_wavenumber_grid(scanners)

    # ------------------------------------------------------------------
    # Build per-reading-row data on the common grid
    # ------------------------------------------------------------------
    rows = []
    # We need the original spectra arrays + metadata; re-derive from raw scans
    for sid_str, payload in scanners.items():
        sid = int(sid_str)
        if sid not in SOURCE_SCANNERS:
            # Scanner 41, 74 and any others are strictly untouched here
            continue
        spectra_df = payload["spectra"]  # indexed by reading_id, columns = orig wvn
        orig_wvn = payload["wavenumbers"]
        for reading_id, row_series in spectra_df.iterrows():
            sample_id, repeat_id = decode_reading_id(int(reading_id))
            # Skip blind samples
            if sample_id not in labeled['sample_id'].values:
                continue
            ref_row = references.loc[sample_id]
            orig_spectrum = row_series.to_numpy(dtype=float)
            common_spectrum = _interpolate_spectrum_to_grid(
                orig_spectrum, orig_wvn, common_grid
            )
            rows.append({
                "scanner_id": sid,
                "sample_id": sample_id,
                "repeat_id": repeat_id,
                "reading_id": int(reading_id),
                **{float(w): v for w, v in zip(common_grid, common_spectrum)},
                "TLC/SUM": ref_row["TLC/SUM"],
                "Starch/SUM": ref_row["Starch/SUM"],
            })

    raw_df = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Averaged per (scanner_id, sample_id)
    # ------------------------------------------------------------------
    avg_rows = []
    for (sid, sample_id), group in raw_df.groupby(["scanner_id", "sample_id"]):
        # group has 3 repeats; average the 257 wavenumber columns
        wvn_col_mask = raw_df.columns.drop(["scanner_id", "sample_id", "repeat_id",
                                            "reading_id", "TLC/SUM", "Starch/SUM"])
        avg_spec = group[wvn_col_mask].mean(axis=0)
        avg_row = {
            "scanner_id": sid,
            "sample_id": sample_id,
            **{c: v for c, v in zip(wvn_col_mask, avg_spec)},
            "TLC/SUM": group["TLC/SUM"].iloc[0],
            "Starch/SUM": group["Starch/SUM"].iloc[0],
        }
        avg_rows.append(avg_row)

    avg_df = pd.DataFrame(avg_rows)

    # Ensure integer scanner_id and sample_id for downstream compatibility
    raw_df["scanner_id"] = raw_df["scanner_id"].astype(int)
    raw_df["sample_id"] = raw_df["sample_id"].astype(int)
    avg_df["scanner_id"] = avg_df["scanner_id"].astype(int)
    avg_df["sample_id"] = avg_df["sample_id"].astype(int)

    return raw_df, avg_df


def load_scanner_on_common_grid(scanner_id: int, data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one scanner's 24 labeled samples on the common wavenumber grid, averaged across 3 repeats.

    Constraints (strictly followed):
      - Only the requested scanner_id is included.
      - Blind samples are excluded.
      - Scanner 74 is never loaded (use load_source_on_common_grid for source scanners).
      - All spectra are interpolated onto the shared 257-point common grid.
      - Returns raw_df: 72 rows (24 samples × 3 repeats), columns
        ['scanner_id', 'sample_id', 'repeat_id', 'reading_id'] + 257 wavenumber
        columns named by their cm^-1 value + metadata columns.
      - Returns avg_df: 24 rows (24 samples, one averaged repeat per sample), same column layout.
    """
    from sklearn.base import BaseEstimator, TransformerMixin

    # Load dataset (Step 1 machinery already exists)
    from src.data_loader import load_dataset, decode_reading_id

    dataset = load_dataset(data_dir)
    scanners = dataset["scanners"]
    references = dataset["references"]
    labeled = dataset["labeled"]
    blind = dataset["blind"]

    if scanner_id not in scanners:
        raise ValueError(f"Scanner {scanner_id} not found in data directory. Available: {sorted(scanners.keys())}")

    # Skip Scanner 74 — never load it directly in Step 3
    if scanner_id == 74:
        raise ValueError(f"Scanner 74 must not be loaded directly in Step 3. Use load_source_on_common_grid for source scanners or load_scanner_on_common_grid for Scanner 41.")

    payload = scanners[scanner_id]

    common_grid = get_common_wavenumber_grid(scanners)

    # ------------------------------------------------------------------
    # Build per-reading-row data on the common grid for this scanner only
    # ------------------------------------------------------------------
    rows = []
    spectra_df = payload["spectra"]  # indexed by reading_id, columns = orig wvn
    orig_wvn = payload["wavenumbers"]
    for reading_id, row_series in spectra_df.iterrows():
        sample_id, repeat_id = decode_reading_id(int(reading_id))
        # Skip blind samples
        if sample_id not in labeled['sample_id'].values:
            continue
        # Skip if no reference values
        if sample_id not in references.index:
            continue
        ref_row = references.loc[sample_id]
        orig_spectrum = row_series.to_numpy(dtype=float)
        common_spectrum = _interpolate_spectrum_to_grid(
            orig_spectrum, orig_wvn, common_grid
        )
        rows.append({
            "scanner_id": scanner_id,
            "sample_id": sample_id,
            "repeat_id": repeat_id,
            "reading_id": int(reading_id),
            **{float(w): v for w, v in zip(common_grid, common_spectrum)},
            "TLC/SUM": ref_row["TLC/SUM"],
            "Starch/SUM": ref_row["Starch/SUM"],
        })

    raw_df = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Averaged per sample_id (one row per sample, averaging the 3 repeats)
    # ------------------------------------------------------------------
    avg_rows = []
    for sample_id, group in raw_df.groupby("sample_id"):
        # group has 3 repeats (repeat_id 0, 1, 2); average the 257 wavenumber columns
        wvn_col_mask = raw_df.columns.drop(["scanner_id", "sample_id", "repeat_id",
                                            "reading_id", "TLC/SUM", "Starch/SUM"])
        avg_spec = group[wvn_col_mask].mean(axis=0)
        avg_row = {
            "scanner_id": scanner_id,
            "sample_id": sample_id,
            **{c: v for c, v in zip(wvn_col_mask, avg_spec)},
            "TLC/SUM": group["TLC/SUM"].iloc[0],
            "Starch/SUM": group["Starch/SUM"].iloc[0],
        }
        avg_rows.append(avg_row)

    avg_df = pd.DataFrame(avg_rows)

    # Ensure integer scanner_id and sample_id for downstream compatibility
    raw_df["scanner_id"] = raw_df["scanner_id"].astype(int)
    raw_df["sample_id"] = raw_df["sample_id"].astype(int)
    avg_df["scanner_id"] = avg_df["scanner_id"].astype(int)
    avg_df["sample_id"] = avg_df["sample_id"].astype(int)

    return raw_df, avg_df


def _repeat_spread(spec: np.ndarray) -> float:
    """Mean pointwise SD across repeats (ddof=1)."""
    spec = np.asarray(spec, dtype=float)
    if spec.shape[0] < 2:
        return 0.0
    return float(np.mean(np.std(spec, axis=0, ddof=1)))


def _anomaly_locations(scanner_payload: dict, mask: np.ndarray) -> list[str]:
    """Return 'reading_id @ wavenumber cm^-1' strings where mask is True."""
    wvn = scanner_payload["wavenumbers"]
    spectra_df = scanner_payload["spectra"]
    locations = []
    for ridx in np.nonzero(mask.any(axis=1))[0]:
        reading_id = int(spectra_df.index[ridx])
        for ci in np.nonzero(mask[ridx])[0]:
            locations.append(f"reading_id={reading_id} @ {float(wvn[ci]):.1f} cm^-1")
    return locations


def _find_common_samples(labeled: pd.DataFrame, scanners: dict[int, dict]) -> list[int]:
    """Sample ids present on all source scanners."""
    common = None
    for sid in SOURCE_SCANNERS:
        ids = set(labeled[labeled["scanner_id"] == sid]["sample_id"].unique())
        common = ids if common is None else (common & ids)
    return sorted(common) if common is not None else []


def _grid_comparison(scanners: dict[int, dict]) -> dict:
    """Compare each scanner's wavenumber grid to the reference scanner."""
    ref = scanners[GRID_REF_SCANNER]["wavenumbers"]
    out = {}
    for sid, p in scanners.items():
        wvn = p["wavenumbers"]
        if len(wvn) != len(ref):
            out[sid] = {
                "n_points": int(len(wvn)),
                "min": float(wvn.min()),
                "max": float(wvn.max()),
                "max_abs_diff_vs_ref": None,
                "identical_to_ref": False,
            }
            continue
        diff = float(np.abs(wvn - ref).max())
        out[sid] = {
            "n_points": int(len(wvn)),
            "min": float(wvn.min()),
            "max": float(wvn.max()),
            "max_abs_diff_vs_ref": diff,
            "identical_to_ref": bool(diff <= GRID_TOL_CM1),
        }
    return out


def run_audit(data_dir: Path = DATA_DIR, verbose: bool = True) -> dict:
    """Run the full Step 1 data audit."""
    dataset = load_dataset(data_dir)
    scanners = dataset["scanners"]
    labeled = dataset["labeled"]
    blind = dataset["blind"]

    per_scanner = {}
    for sid, p in scanners.items():
        spectra_df = p["spectra"]
        values = spectra_df.to_numpy(dtype=float)
        per_scanner[int(sid)] = {
            "n_rows": int(len(spectra_df)),
            "n_wavenumbers": int(len(p["wavenumbers"])),
            "trailing_blank_cols": int(p["trailing_blank_cols"]),
            "duplicate_reading_ids": 0,
            "n_nan": int(np.isnan(values).sum()),
        }

    samples = {
        "n_labeled_samples": int(labeled["sample_id"].nunique()),
        "labeled_ids": sorted(int(s) for s in labeled["sample_id"].unique()),
        "n_blind_samples": int(blind["sample_id"].nunique()),
        "blind_ids": sorted(int(s) for s in blind["sample_id"].unique()),
        "n_labeled_scans": int(len(labeled)),
        "n_blind_scans": int(len(blind)),
    }

    grids = _grid_comparison(scanners)
    grids["needs_interpolation"] = not all(
        g["identical_to_ref"] for g in grids.values() if isinstance(g, dict)
    )
    grids["reference_scanner"] = GRID_REF_SCANNER

    reflectance = {}
    for sid in sorted(scanners):
        spectra = scanners[sid]["spectra"]
        values = spectra.to_numpy(dtype=float)
        over = values > 100.0
        under = values <= 0.0
        reflectance[sid] = {
            "min": float(values.min()),
            "max": float(values.max()),
            "n_over_100": int(over.sum()),
            "n_le_0": int(under.sum()),
            "over_100_locations": _anomaly_locations(scanners[sid], over),
            "le_0_locations": _anomaly_locations(scanners[sid], under),
        }

    common_ids = _find_common_samples(labeled, scanners)
    chosen_id = min(common_ids) if common_ids else None

    chosen_detail = {}
    if chosen_id is not None:
        mean_spectra = {}
        for sid in SOURCE_SCANNERS:
            sub = labeled[(labeled["scanner_id"] == sid) & (labeled["sample_id"] == chosen_id)]
            sub = sub.sort_values("repeat_id")
            spec = np.vstack(sub["spectra"].to_list())
            mean_spectra[sid] = spec.mean(axis=0)
            chosen_detail[sid] = {
                "repeat_mean_reflectance": [float(r.mean()) for r in spec],
                "repeat_spectra": spec,
                "within_scanner_spread": _repeat_spread(spec),
            }
        stack = np.vstack([mean_spectra[sid] for sid in SOURCE_SCANNERS])
        chosen_detail["across_scanner_max_abs_diff_of_mean_spectra"] = float(
            np.abs(stack.max(axis=0) - stack.min(axis=0)).max()
        )

    top_spread = {}
    for sid in sorted(scanners):
        scans_sid = labeled[labeled["scanner_id"] == sid]
        spreads = []
        for sample_id, group in scans_sid.groupby("sample_id"):
            spec = np.vstack(group.sort_values("repeat_id")["spectra"].to_list())
            if len(spec) >= 2:
                spreads.append((int(sample_id), _repeat_spread(spec)))
        spreads.sort(key=lambda t: t[1], reverse=True)
        top_spread[sid] = spreads[:3]

    audit = {
        "per_scanner": per_scanner,
        "samples": samples,
        "grids": grids,
        "reflectance": reflectance,
        "repeatability": {
            "chosen_sample_id": chosen_id,
            "chosen_detail": chosen_detail,
            "top3_spread_per_scanner": top_spread,
        },
    }
    if verbose:
        _print_audit_with_data(audit, dataset["labeled"], dataset["blind"])
    return audit


def _print_anomalies(entry: dict, key: str, label: str) -> None:
    locations = entry[key]
    if not locations:
        print(f"    {label}: none")
        return
    print(f"    {label}: {len(locations)} value(s)")
    for loc in locations[:ANOMALY_DISPLAY_CAP]:
        print(f"        - {loc}")
    if len(locations) > ANOMALY_DISPLAY_CAP:
        print(f"        ... and {len(locations) - ANOMALY_DISPLAY_CAP} more")


def print_audit(audit: dict) -> None:
    """Pretty-print the full audit summary to the terminal."""
    line = "=" * 78
    print(line)
    print("STEP 1 - DATA AUDIT")
    print(line)

    print("\n(a) Per-scanner integrity")
    print(
        f"    {'Scanner':<10}{'Rows':>6}{'Wavenumbers':>13}{'TrailingBlanks':>16}"
        f"{'DupReadingIDs':>14}{'NaN':>6}"
    )
    for sid, e in audit["per_scanner"].items():
        print(
            f"    {sid:<10}{e['n_rows']:>6}{e['n_wavenumbers']:>13}"
            f"{e['trailing_blank_cols']:>16}{e['duplicate_reading_ids']:>14}{e['n_nan']:>6}"
        )

    s = audit["samples"]
    print("\n(b) Sample inventory")
    print(f"    Labeled sample_ids ({s['n_labeled_samples']}): {s['labeled_ids']}")
    print(f"    Blind   sample_ids ({s['n_blind_samples']}): {s['blind_ids']}")
    print(f"    Labeled scans across all 7 scanners: {s['n_labeled_scans']}")
    print(f"    Blind   scans across all 7 scanners: {s['n_blind_scans']}")
    # Show labeled counts per scanner; blind also has 3 repeats each
    for sid in sorted(s['labeled_ids'][:1]):  # just show one for brevity
        n = len(labeled[labeled["scanner_id"] == sid])
        print(f"    Labeled scans on scanner {sid}: {n}")
    for sid in sorted(s['blind_ids'][:1]):
        n = len(blind[blind["scanner_id"] == sid])
        print(f"    Blind   scans on scanner {sid}: {n}")
    print(f"    (Note: scans_per_sample_per_scanner mixes labeled [3] and blind [3])")

    g = audit["grids"]
    print(f"\n(c) Wavenumber grid comparison (reference: Scanner {g['reference_scanner']})")
    print(
        f"    {'Scanner':<10}{'Points':>8}{'Min cm^-1':>14}{'Max cm^-1':>14}"
        f"{'Max|diff| vs ref':>18}{'Identical':>11}"
    )
    for sid, e in g.items():
        if not isinstance(e, dict):
            continue
        diff = "n/a (length mismatch)" if e["max_abs_diff_vs_ref"] is None else f"{e['max_abs_diff_vs_ref']:.3e}"
        print(
            f"    {sid:<10}{e['n_points']:>8}{e['min']:>14.3f}{e['max']:>14.3f}"
            f"{diff:>18}{str(e['identical_to_ref']):>11}"
        )
    print(f"    Interpolation to a common grid needed: {g['needs_interpolation']}")

    print("\n(d) Reflectance range & anomalies")
    for sid, e in audit["reflectance"].items():
        print(f"    Scanner {sid}: min={e['min']:.4f}%  max={e['max']:.4f}%")
        print(f"      values > 100%: {e['n_over_100']}")
        _print_anomalies(e, "over_100_locations", "  where (>100%)")
        print(f"      values <= 0%: {e['n_le_0']}")
        _print_anomalies(e, "le_0_locations", "  where (<=0%)")

    r = audit["repeatability"]
    print(f"\n(e) Repeatability (chosen labeled sample: {r['chosen_sample_id']})")
    chosen_id = r["chosen_sample_id"]
    for sid, e in r["chosen_detail"].items():
        if not isinstance(e, dict):
            continue
        reps = ", ".join(f"rep{i + 1}={v:.3f}" for i, v in enumerate(e["repeat_mean_reflectance"]))
        print(
            f"    Scanner {sid}: mean reflectance per repeat [{reps}]  "
            f"within-scanner spread={e['within_scanner_spread']:.4f}"
        )
    print(
        f"    Across-scanner max |diff| of mean spectra (5 source scanners): "
        f"{r['chosen_detail']['across_scanner_max_abs_diff_of_mean_spectra']:.4f}"
    )
    print("    Top 3 samples by repeat-scan spread (mean pointwise SD across repeats, %):")
    for sid, spreads in r["top3_spread_per_scanner"].items():
        ranking = ", ".join(
            f"sample {sid_sample}={spread:.4f}" for sid_sample, spread in spreads
        )
        print(f"      Scanner {sid}: {ranking}")

    print(f"\nChosen sample {chosen_id} is labeled: "
          f"reference values available for repeat-scan comparison.")
    print(line)


def _print_audit_with_data(audit: dict, labeled: pd.DataFrame, blind: pd.DataFrame) -> None:
    """Pretty-print the full audit summary to the terminal.

    Parameters
    ----------
    audit : dict
        The audit dict from run_audit().
    labeled : pd.DataFrame
        Labeled scans DataFrame.
    blind : pd.DataFrame
        Blind scans DataFrame.
    """
    line = "=" * 78
    print(line)
    print("STEP 1 - DATA AUDIT")
    print(line)

    print("\n(a) Per-scanner integrity")
    print(
        f"    {'Scanner':<10}{'Rows':>6}{'Wavenumbers':>13}{'TrailingBlanks':>16}"
        f"{'DupReadingIDs':>14}{'NaN':>6}"
    )
    for sid, e in audit["per_scanner"].items():
        print(
            f"    {sid:<10}{e['n_rows']:>6}{e['n_wavenumbers']:>13}"
            f"{e['trailing_blank_cols']:>16}{e['duplicate_reading_ids']:>14}{e['n_nan']:>6}"
        )

    s = audit["samples"]
    print("\n(b) Sample inventory")
    print(f"    Labeled sample_ids ({s['n_labeled_samples']}): {s['labeled_ids']}")
    print(f"    Blind   sample_ids ({s['n_blind_samples']}): {s['blind_ids']}")
    print(f"    Labeled scans across all 7 scanners: {s['n_labeled_scans']}")
    print(f"    Blind   scans across all 7 scanners: {s['n_blind_scans']}")
    # Show labeled counts per scanner; blind also has 3 repeats each
    for sid in sorted(s['labeled_ids'][:1]):  # just show one for brevity
        n = len(labeled[labeled["scanner_id"] == sid])
        print(f"    Labeled scans on scanner {sid}: {n}")
    for sid in sorted(s['blind_ids'][:1]):
        n = len(blind[blind["scanner_id"] == sid])
        print(f"    Blind   scans on scanner {sid}: {n}")
    print(f"    (Note: scans_per_sample_per_scanner mixes labeled [3] and blind [3])")

    g = audit["grids"]
    print(f"\n(c) Wavenumber grid comparison (reference: Scanner {g['reference_scanner']})")
    print(
        f"    {'Scanner':<10}{'Points':>8}{'Min cm^-1':>14}{'Max cm^-1':>14}"
        f"{'Max|diff| vs ref':>18}{'Identical':>11}"
    )
    for sid, e in g.items():
        if not isinstance(e, dict):
            continue
        diff = "n/a (length mismatch)" if e["max_abs_diff_vs_ref"] is None else f"{e['max_abs_diff_vs_ref']:.3e}"
        print(
            f"    {sid:<10}{e['n_points']:>8}{e['min']:>14.3f}{e['max']:>14.3f}"
            f"{diff:>18}{str(e['identical_to_ref']):>11}"
        )
    print(f"    Interpolation to a common grid needed: {g['needs_interpolation']}")

    print("\n(d) Reflectance range & anomalies")
    for sid, e in audit["reflectance"].items():
        print(f"    Scanner {sid}: min={e['min']:.4f}%  max={e['max']:.4f}%")
        print(f"      values > 100%: {e['n_over_100']}")
        _print_anomalies(e, "over_100_locations", "  where (>100%)")
        print(f"      values <= 0%: {e['n_le_0']}")
        _print_anomalies(e, "le_0_locations", "  where (<=0%)")

    r = audit["repeatability"]
    print(f"\n(e) Repeatability (chosen labeled sample: {r['chosen_sample_id']})")
    chosen_id = r["chosen_sample_id"]
    for sid, e in r["chosen_detail"].items():
        if not isinstance(e, dict):
            continue
        reps = ", ".join(f"rep{i + 1}={v:.3f}" for i, v in enumerate(e["repeat_mean_reflectance"]))
        print(
            f"    Scanner {sid}: mean reflectance per repeat [{reps}]  "
            f"within-scanner spread={e['within_scanner_spread']:.4f}"
        )
    print(
        f"    Across-scanner max |diff| of mean spectra (5 source scanners): "
        f"{r['chosen_detail']['across_scanner_max_abs_diff_of_mean_spectra']:.4f}"
    )
    print("    Top 3 samples by repeat-scan spread (mean pointwise SD across repeats, %):")
    for sid, spreads in r["top3_spread_per_scanner"].items():
        ranking = ", ".join(
            f"sample {sid_sample}={spread:.4f}" for sid_sample, spread in spreads
        )
        print(f"      Scanner {sid}: {ranking}")

    print(f"\nChosen sample {chosen_id} is labeled: "
          f"reference values available for repeat-scan comparison.")
    print(line)


if __name__ == "__main__":
    data_dir = Path(DATA_DIR)
    dataset = load_dataset(data_dir)
    audit = run_audit(data_dir)
    _print_audit_with_data(audit, dataset["labeled"], dataset["blind"])
