import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
######################运行方式
##python build_master.py --prefer_prior --win_cog 90 --win_plasma 180 --win_mri 365 --win_amy 365 --out_csv data/MASTER_TAU_ANCHOR_with_APOE4.csv --out_schema data/MASTER_TAU_ANCHOR_schema.json

# -----------------------------
# Basic utils
# -----------------------------
def to_dt(x):
    return pd.to_datetime(x, errors="coerce")


def ensure_rid(df: pd.DataFrame) -> pd.DataFrame:
    if "RID" not in df.columns:
        raise RuntimeError("Missing RID column.")
    df["RID"] = pd.to_numeric(df["RID"], errors="coerce").astype("Int64")
    return df


def norm_viscode(df: pd.DataFrame) -> pd.DataFrame:
    v = "VISCODE2" if "VISCODE2" in df.columns else ("VISCODE" if "VISCODE" in df.columns else None)
    if v is None:
        df["VISCODE_NORM"] = pd.NA
    else:
        s = df[v].astype(str)
        s = s.replace({"nan": np.nan, "None": np.nan})
        df["VISCODE_NORM"] = s
    return df


def pick_first_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def make_amy_pos(series: pd.Series) -> pd.Series:
    # AMYLOID_STATUS often POS/NEG, sometimes 1/0
    if series.dtype == object:
        m = series.astype(str).str.upper().map({"POS": 1, "NEG": 0})
        return m.astype("Int64")
    return pd.to_numeric(series, errors="coerce").astype("Int64")


# -----------------------------
# Column selectors
# -----------------------------
def pick_tau_roi_suvr_cols(tau: pd.DataFrame) -> List[str]:
    """
    Tau file contains many *_SUVR columns (including ref regions).
    For ROI-level modeling, we usually keep cortical CTX_*_SUVR,
    excluding meta-temporal and obvious reference regions.
    """
    suvr_cols = [c for c in tau.columns if str(c).endswith("_SUVR")]
    drop = set([
        "META_TEMPORAL_SUVR",
        "INFERIORCEREBELLUM_SUVR",
        "ERODED_SUBCORTICALWM_SUVR",
        "WHOLECEREBELLUM_SUVR",
        "CEREBELLUM_CORTEX_SUVR",
        "COMPOSITE_REF_SUVR",
    ])
    suvr_cols = [c for c in suvr_cols if c not in drop]

    # Prefer cortical CTX_* if present (most “68/148” are CTX_…)
    ctx = [c for c in suvr_cols if str(c).startswith("CTX_")]
    if len(ctx) >= 20:  # heuristic: if we have enough CTX, use them
        return sorted(ctx)

    return sorted(suvr_cols)


def pick_fs_ta_cols(fsx7: pd.DataFrame) -> List[str]:
    # Keep your current TA-style features (matches your existing master).
    cols = [c for c in fsx7.columns if re.match(r"^ST\d+TA$", str(c))]
    return sorted(cols)


def pick_plasma_cols(plasma: pd.DataFrame) -> List[str]:
    # Small interpretable plasma panel (edit as you like)
    want = [
        "pT217_F", "pT181_F",
        "GFAP_Q", "NfL_Q",
        "AB42_F", "AB40_F", "AB42_AB40_F",
        "pT217_AB42_F",
    ]
    return [c for c in want if c in plasma.columns]


def pick_cog_cols(adni: pd.DataFrame) -> List[str]:
    want = [
        "DX", "DX_bl",
        "AGE", "PTGENDER", "PTEDUCAT",
        "MMSE", "CDRSB", "ADAS13", "FAQ", "MOCA",
        "RAVLT_immediate", "RAVLT_learning", "RAVLT_forgetting",
    ]
    return [c for c in want if c in adni.columns]


# -----------------------------
# Nearest-neighbor matcher
# -----------------------------
def choose_nearest_row(
    sub: pd.DataFrame,
    anchor_date: pd.Timestamp,
    window_days: int,
    date_col: str,
    prefer_prior: bool = True,
    prefer_viscode: Optional[str] = None,
) -> Tuple[Optional[pd.Series], Optional[int]]:
    """
    Select nearest row within +/- window_days.
    Priority:
      1) same VISCODE_NORM (if provided) within window, then nearest date
      2) any row within window, nearest date
    Tie-break:
      - prefer prior (delta <= 0) if prefer_prior
    Returns (row, delta_days)
    """
    if sub is None or len(sub) == 0:
        return None, None

    dates = to_dt(sub[date_col])
    ok = dates.notna()
    sub = sub.loc[ok].copy()
    if len(sub) == 0:
        return None, None

    dates = to_dt(sub[date_col])
    delta = (dates - anchor_date).dt.days
    in_win = delta.abs() <= window_days
    sub = sub.loc[in_win].copy()
    if len(sub) == 0:
        return None, None

    sub["_delta"] = (to_dt(sub[date_col]) - anchor_date).dt.days

    # 1) try same VISCODE_NORM
    if prefer_viscode is not None and "VISCODE_NORM" in sub.columns:
        same_v = sub["VISCODE_NORM"].astype(str).eq(str(prefer_viscode))
        cand = sub.loc[same_v].copy()
        if len(cand) > 0:
            return pick_best(cand, prefer_prior=prefer_prior)

    # 2) otherwise any within window
    return pick_best(sub, prefer_prior=prefer_prior)


def pick_best(cand: pd.DataFrame, prefer_prior: bool) -> Tuple[pd.Series, int]:
    # Sort by |delta|, then by prior preference
    cand["_abs"] = cand["_delta"].abs()

    if prefer_prior:
        # prior rows (delta <= 0) get precedence when abs ties
        cand["_prior_rank"] = (cand["_delta"] > 0).astype(int)  # 0 for prior/same-day, 1 for future
        cand = cand.sort_values(["_abs", "_prior_rank", "_delta"], ascending=[True, True, True])
    else:
        cand = cand.sort_values(["_abs", "_delta"], ascending=[True, True])

    row = cand.iloc[0]
    return row, int(row["_delta"])


# -----------------------------
# Tau positivity threshold
# -----------------------------
def compute_tau_pos_std_threshold(master: pd.DataFrame) -> Dict:
    """
    Compute tau_pos_std threshold using Aβ- CN mean + 2SD.
    Requires columns: META_TEMPORAL_SUVR, amy_pos, DX.
    """
    needed = {"META_TEMPORAL_SUVR", "amy_pos", "DX"}
    if not needed.issubset(set(master.columns)):
        return {"ok": False, "reason": f"Missing columns: {sorted(list(needed - set(master.columns)))}"}

    x = master.copy()
    x["META_TEMPORAL_SUVR"] = pd.to_numeric(x["META_TEMPORAL_SUVR"], errors="coerce")
    amy = pd.to_numeric(x["amy_pos"], errors="coerce")
    dx = x["DX"].astype(str)

    ref = x.loc[(dx == "CN") & (amy == 0), "META_TEMPORAL_SUVR"].dropna()
    if len(ref) < 30:
        return {"ok": False, "reason": f"Too few Aβ- CN samples (n={len(ref)})"}

    mu = float(ref.mean())
    sd = float(ref.std(ddof=0))
    thr = float(mu + 2.0 * sd)

    return {
        "ok": True,
        "method": "Aβ- CN mean + 2SD",
        "dx_ref": ["CN"],
        "n_ref": int(len(ref)),
        "ref_mean": mu,
        "ref_sd": sd,
        "thr": thr,
        "ref_p97p5": float(np.quantile(ref, 0.975)),
    }


# -----------------------------
# Main builder
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adnimerge", type=str, default="data/raw/ADNIMERGE.csv")
    ap.add_argument("--apoeres", type=str, default="data/raw/APOERES.csv")
    ap.add_argument("--amy", type=str, default="data/raw/UCBERKELEY_AMY_6MM.csv")
    ap.add_argument("--tau", type=str, default="data/raw/UCBERKELEY_TAU_6MM.csv")
    ap.add_argument("--fsx7", type=str, default="data/raw/UCSFFSX7.csv")
    ap.add_argument("--plasma", type=str, default="data/raw/UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv")

    ap.add_argument("--out_csv", type=str, default="data/MASTER_TAU_ANCHOR_with_APOE4.csv")
    ap.add_argument("--out_schema", type=str, default="data/MASTER_TAU_ANCHOR_schema.json")

    ap.add_argument("--win_cog", type=int, default=90)
    ap.add_argument("--win_plasma", type=int, default=180)
    ap.add_argument("--win_mri", type=int, default=365)
    ap.add_argument("--win_amy", type=int, default=365)

    ap.add_argument("--prefer_prior", action="store_true", help="Prefer records prior to tau-PET if tie/close.")
    ap.add_argument("--make_roi_pos", action="store_true", help="Also create ROI_POS1p4 columns (appendix).")
    ap.add_argument("--roi_thr", type=float, default=1.4)
    ap.add_argument("--tau_thr_14", type=float, default=1.4)

    args = ap.parse_args()

    # Load
    adni = pd.read_csv(args.adnimerge, low_memory=False)
    apo = pd.read_csv(args.apoeres, low_memory=False)
    amy = pd.read_csv(args.amy, low_memory=False)
    tau = pd.read_csv(args.tau, low_memory=False)
    fsx7 = pd.read_csv(args.fsx7, low_memory=False)
    plasma = pd.read_csv(args.plasma, low_memory=False)

    # Normalize RID + VISCODE
    for df in [adni, amy, tau, fsx7, plasma]:
        ensure_rid(df)
        norm_viscode(df)
    ensure_rid(apo)
    norm_viscode(apo)

    # Date columns
    adni_date = pick_first_col(adni, ["EXAMDATE"])
    plasma_date = pick_first_col(plasma, ["EXAMDATE"])
    mri_date = pick_first_col(fsx7, ["EXAMDATE"])
    amy_date = pick_first_col(amy, ["SCANDATE"])
    tau_date = pick_first_col(tau, ["SCANDATE"])

    if tau_date is None:
        raise RuntimeError("Tau file missing SCANDATE.")
    if adni_date is None:
        raise RuntimeError("ADNIMERGE missing EXAMDATE.")
    if plasma_date is None:
        raise RuntimeError("PLASMA missing EXAMDATE.")
    if mri_date is None:
        raise RuntimeError("FSX7 missing EXAMDATE.")
    if amy_date is None:
        raise RuntimeError("AMY file missing SCANDATE.")

    # Restrict tau tracer to FTP only
    tracer_col = pick_first_col(tau, ["TRACER"])
    if tracer_col is not None:
        tau = tau[tau[tracer_col].astype(str).str.upper().eq("FTP")].copy()

    # Anchor table: one row per tau scan
    tau["TAU_SCANDATE"] = to_dt(tau[tau_date])
    tau = tau[tau["TAU_SCANDATE"].notna()].copy()

    tau_roi_cols = pick_tau_roi_suvr_cols(tau)
    anchor_cols = ["RID", "VISCODE_NORM", "TAU_SCANDATE", "META_TEMPORAL_SUVR"] + tau_roi_cols
    missing = [c for c in anchor_cols if c not in tau.columns]
    if missing:
        raise RuntimeError(f"Tau missing columns: {missing[:10]}")

    anchor = tau[anchor_cols].copy()

    # Prepare modality subsets + columns to keep
    cog_cols = ["RID", "VISCODE_NORM", adni_date] + pick_cog_cols(adni)
    cog_cols = list(dict.fromkeys([c for c in cog_cols if c in adni.columns]))  # unique + exist
    adni_sub = adni[cog_cols].copy()
    adni_sub["COG_DATE"] = to_dt(adni_sub[adni_date])

    plasma_cols = ["RID", "VISCODE_NORM", plasma_date] + pick_plasma_cols(plasma)
    plasma_cols = list(dict.fromkeys([c for c in plasma_cols if c in plasma.columns]))
    plasma_sub = plasma[plasma_cols].copy()
    plasma_sub["PLASMA_DATE"] = to_dt(plasma_sub[plasma_date])

    mri_cols = ["RID", "VISCODE_NORM", mri_date] + pick_fs_ta_cols(fsx7)
    mri_cols = list(dict.fromkeys([c for c in mri_cols if c in fsx7.columns]))
    fsx7_sub = fsx7[mri_cols].copy()
    fsx7_sub["MRI_DATE"] = to_dt(fsx7_sub[mri_date])

    amy_cols = ["RID", "VISCODE_NORM", amy_date, "AMYLOID_STATUS", "CENTILOIDS", "SUMMARY_SUVR", "TRACER"]
    amy_cols = [c for c in amy_cols if c in amy.columns]
    amy_sub = amy[amy_cols].copy()
    amy_sub["AMY_SCANDATE"] = to_dt(amy_sub[amy_date])

    # Index by RID for speed
    adni_by = {rid: g for rid, g in adni_sub.groupby("RID")}
    plasma_by = {rid: g for rid, g in plasma_sub.groupby("RID")}
    mri_by = {rid: g for rid, g in fsx7_sub.groupby("RID")}
    amy_by = {rid: g for rid, g in amy_sub.groupby("RID")}

    # APOE4: ADNIMERGE already has APOE4, but APOERES has GENOTYPE and APOE4 may exist in ADNIMERGE.
    # We'll keep APOE4 as-is from ADNIMERGE; optionally you can derive from APOERES if needed later.

    # Build rows
    out_rows = []
    stats = {
        "n_anchor": int(len(anchor)),
        "match": {
            "cog": {"ok": 0, "fail": 0, "deltas": []},
            "plasma": {"ok": 0, "fail": 0, "deltas": []},
            "mri": {"ok": 0, "fail": 0, "deltas": []},
            "amy": {"ok": 0, "fail": 0, "deltas": []},
        }
    }

    prefer_prior = bool(args.prefer_prior)

    for _, a in anchor.iterrows():
        rid = int(a["RID"])
        vcode = a["VISCODE_NORM"]
        tau_date_val = a["TAU_SCANDATE"]
        base = a.to_dict()

        # --- cognition ---
        g = adni_by.get(rid, None)
        row, dd = choose_nearest_row(
            g, tau_date_val, args.win_cog, "COG_DATE",
            prefer_prior=prefer_prior, prefer_viscode=vcode
        )
        if row is None:
            stats["match"]["cog"]["fail"] += 1
            base["cog_delta_days"] = np.nan
        else:
            stats["match"]["cog"]["ok"] += 1
            stats["match"]["cog"]["deltas"].append(dd)
            base["cog_delta_days"] = dd
            for c in pick_cog_cols(adni_sub):
                if c in row.index:
                    base[c] = row[c]

        # --- plasma ---
        g = plasma_by.get(rid, None)
        row, dd = choose_nearest_row(
            g, tau_date_val, args.win_plasma, "PLASMA_DATE",
            prefer_prior=prefer_prior, prefer_viscode=vcode
        )
        if row is None:
            stats["match"]["plasma"]["fail"] += 1
            base["plasma_delta_days"] = np.nan
        else:
            stats["match"]["plasma"]["ok"] += 1
            stats["match"]["plasma"]["deltas"].append(dd)
            base["plasma_delta_days"] = dd
            for c in pick_plasma_cols(plasma_sub):
                if c in row.index:
                    base[c] = row[c]

        # --- MRI ---
        g = mri_by.get(rid, None)
        row, dd = choose_nearest_row(
            g, tau_date_val, args.win_mri, "MRI_DATE",
            prefer_prior=prefer_prior, prefer_viscode=vcode
        )
        if row is None:
            stats["match"]["mri"]["fail"] += 1
            base["mri_delta_days"] = np.nan
        else:
            stats["match"]["mri"]["ok"] += 1
            stats["match"]["mri"]["deltas"].append(dd)
            base["mri_delta_days"] = dd
            for c in pick_fs_ta_cols(fsx7_sub):
                if c in row.index:
                    base[c] = row[c]

        # --- amyloid PET ---
        g = amy_by.get(rid, None)
        row, dd = choose_nearest_row(
            g, tau_date_val, args.win_amy, "AMY_SCANDATE",
            prefer_prior=prefer_prior, prefer_viscode=vcode
        )
        if row is None:
            stats["match"]["amy"]["fail"] += 1
            base["amy_delta_days"] = np.nan
        else:
            stats["match"]["amy"]["ok"] += 1
            stats["match"]["amy"]["deltas"].append(dd)
            base["amy_delta_days"] = dd
            for c in ["AMYLOID_STATUS", "CENTILOIDS", "SUMMARY_SUVR", "TRACER"]:
                if c in row.index:
                    base[c] = row[c]

        out_rows.append(base)

    master = pd.DataFrame(out_rows)

    # amy_pos
    if "AMYLOID_STATUS" in master.columns:
        master["amy_pos"] = make_amy_pos(master["AMYLOID_STATUS"])
    else:
        master["amy_pos"] = pd.NA

    # Normalize sex/education naming (optional)
    if "SEX" not in master.columns and "PTGENDER" in master.columns:
        master["SEX"] = master["PTGENDER"]
    if "EDUCATION" not in master.columns and "PTEDUCAT" in master.columns:
        master["EDUCATION"] = master["PTEDUCAT"]

    # tau labels
    master["META_TEMPORAL_SUVR"] = pd.to_numeric(master["META_TEMPORAL_SUVR"], errors="coerce")
    master["tau_pos_14"] = (master["META_TEMPORAL_SUVR"] > float(args.tau_thr_14)).astype("Int64")
    master.loc[master["META_TEMPORAL_SUVR"].isna(), "tau_pos_14"] = pd.NA

    thr_info = compute_tau_pos_std_threshold(master)
    if thr_info.get("ok", False):
        thr = float(thr_info["thr"])
        master["tau_pos_std_thr"] = thr
        master["tau_pos_std"] = (master["META_TEMPORAL_SUVR"] > thr).astype("Int64")
        master.loc[master["META_TEMPORAL_SUVR"].isna(), "tau_pos_std"] = pd.NA
    else:
        master["tau_pos_std_thr"] = np.nan
        master["tau_pos_std"] = pd.NA

    # Optional ROI_POS (appendix)
    roi_thr = float(args.roi_thr)
    roi_pos_cols = []
    if args.make_roi_pos:
        for c in tau_roi_cols:
            v = pd.to_numeric(master[c], errors="coerce")
            new_c = f"{c}_POS{roi_thr:g}".replace(".", "p")
            master[new_c] = (v > roi_thr).astype("Int64")
            master.loc[v.isna(), new_c] = pd.NA
            roi_pos_cols.append(new_c)

    # Summarize deltas
    def summarize_deltas(deltas: List[int]) -> Dict:
        if len(deltas) == 0:
            return {"n": 0}
        arr = np.array(deltas)
        return {
            "n": int(len(arr)),
            "median": float(np.median(arr)),
            "p25": float(np.percentile(arr, 25)),
            "p75": float(np.percentile(arr, 75)),
            "mean_abs": float(np.mean(np.abs(arr))),
            "max_abs": float(np.max(np.abs(arr))),
            "pct_prior_or_same": float(np.mean(arr <= 0)),
        }

    for k in ["cog", "plasma", "mri", "amy"]:
        stats["match"][k]["summary"] = summarize_deltas(stats["match"][k]["deltas"])
        # drop raw deltas list from schema to keep it small
        stats["match"][k].pop("deltas", None)

    schema = {
        "anchor": {
            "modality": "tau-PET",
            "tracer": "FTP",
            "anchor_date_col": "TAU_SCANDATE",
            "anchor_key": ["RID", "TAU_SCANDATE"],
        },
        "windows_days": {
            "cognition_adnimerge": args.win_cog,
            "plasma_upenn": args.win_plasma,
            "mri_ucsffsx7": args.win_mri,
            "amyloid_ucb": args.win_amy,
        },
        "matching_policy": {
            "priority": ["same VISCODE_NORM within window", "nearest date within window"],
            "prefer_prior": prefer_prior,
        },
        "tau_labels": {
            "tau_pos_14": {"rule": f"META_TEMPORAL_SUVR > {args.tau_thr_14}"},
            "tau_pos_std": thr_info,
        },
        "tau_roi": {
            "roi_suvr_cols_count": int(len(tau_roi_cols)),
            "roi_suvr_cols_example": tau_roi_cols[:12],
            "roi_pos_cols_count": int(len(roi_pos_cols)),
        },
        "matching_stats": stats,
        "rows": int(len(master)),
        "columns": {
            "key": ["RID", "TAU_SCANDATE"],
            "delta_cols": ["cog_delta_days", "plasma_delta_days", "mri_delta_days", "amy_delta_days"],
        }
    }

    # Save
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(out_csv, index=False)

    out_schema = Path(args.out_schema)
    with open(out_schema, "w", encoding="utf-8") as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)

    print("Saved:", str(out_csv))
    print("Saved schema:", str(out_schema))
    if thr_info.get("ok", False):
        print(f"tau_pos_std threshold: {thr_info['thr']:.6f}  (n_ref={thr_info['n_ref']}, mean={thr_info['ref_mean']:.6f}, sd={thr_info['ref_sd']:.6f})")


if __name__ == "__main__":
    main()
