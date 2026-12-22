# build_roi_thresholds_ab_cn.py
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

#python build_roi_thresholds_ab_cn.py --master_csv data/MASTER_TAU_ANCHOR_with_APOE4.csv --roi_list_txt preprocessing/roi_cols_68.txt --out_csv data/roi_thresholds_ab_cn.csv --out_json data/roi_thresholds_ab_cn.json
def load_roi_list(txt_path: str):
    p = Path(txt_path)
    if not p.exists():
        raise FileNotFoundError(f"ROI list not found: {txt_path}")
    cols = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                cols.append(s)
    return cols


def normalize_dx(x):
    # make DX robust: CN, MCI, AD etc
    if pd.isna(x):
        return None
    s = str(x).strip().upper()
    # common variants
    if s in {"CN", "NC", "CONTROL", "NORMAL"}:
        return "CN"
    if "MCI" in s:
        return "MCI"
    if s in {"AD", "ALZ", "ALZHEIMER", "ALZHEIMERS"}:
        return "AD"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master_csv", required=True, help="ADNI master CSV")
    ap.add_argument("--roi_list_txt", required=True, help="68 ROI list")
    ap.add_argument("--out_json", required=True, help="output threshold JSON")
    ap.add_argument("--out_csv", required=True, help="output threshold CSV")
    ap.add_argument("--amy_col", default="amy_pos")
    ap.add_argument("--dx_col", default="DX")
    ap.add_argument("--ref_dx", default="CN", help="Reference DX label (default CN)")
    ap.add_argument("--ref_amy", type=int, default=0, help="Reference amy label (default 0 for Aβ-)")
    ap.add_argument("--min_ref_n", type=int, default=50, help="Min n in ref group per ROI; below this still compute but flag")
    ap.add_argument("--quantile", type=float, default=0.95, help="Quantile for scheme B (default 0.95)")
    args = ap.parse_args()

    df = pd.read_csv(args.master_csv, low_memory=False)
    roi_cols = load_roi_list(args.roi_list_txt)
    if len(roi_cols) != 68:
        raise RuntimeError(f"Expected 68 ROI cols, got {len(roi_cols)}")

    # sanity: ROI cols exist
    missing = [c for c in roi_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing ROI columns in master (showing first 10): {missing[:10]} total={len(missing)}")

    # build ref group mask: amy_pos==0 & DX==CN
    if args.dx_col not in df.columns:
        raise RuntimeError(f"DX column not found: {args.dx_col}")
    if args.amy_col not in df.columns:
        raise RuntimeError(f"Amy column not found: {args.amy_col}")

    dx_norm = df[args.dx_col].apply(normalize_dx)
    amy = pd.to_numeric(df[args.amy_col], errors="coerce")

    ref_mask = (amy == args.ref_amy) & (dx_norm == args.ref_dx.upper())
    ref_df = df.loc[ref_mask].copy()

    print("=== ROI Threshold Builder (Aβ- CN) ===")
    print("master:", args.master_csv)
    print("roi_list:", args.roi_list_txt)
    print("ref definition:", f"{args.amy_col}=={args.ref_amy} AND {args.dx_col}=={args.ref_dx.upper()}")
    print("n_ref_rows:", int(len(ref_df)))

    rows = []
    for c in roi_cols:
        x = pd.to_numeric(ref_df[c], errors="coerce").to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        n = int(len(x))
        if n == 0:
            mu = sd = q = np.nan
            thr_a = thr_b = np.nan
        else:
            mu = float(np.mean(x))
            sd = float(np.std(x, ddof=0))
            q = float(np.quantile(x, args.quantile))
            thr_a = float(mu + 2.0 * sd)  # Scheme A
            thr_b = q                      # Scheme B

        rows.append({
            "roi": c,
            "n_ref": n,
            "mean": mu,
            "sd": sd,
            f"q{int(args.quantile*100)}": q,
            "thr_mean2sd": thr_a,
            "thr_q": thr_b,
            "flag_low_n": bool(n < args.min_ref_n),
        })

    out_df = pd.DataFrame(rows)

    # save CSV
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)

    # save JSON: two dicts for easy downstream labeling
    thr_mean2sd = {r["roi"]: r["thr_mean2sd"] for r in rows}
    thr_q = {r["roi"]: r["thr_q"] for r in rows}
    payload = {
        "ref_definition": {
            "amy_col": args.amy_col,
            "amy_value": args.ref_amy,
            "dx_col": args.dx_col,
            "dx_value": args.ref_dx.upper(),
            "n_ref_rows": int(len(ref_df)),
        },
        "quantile": args.quantile,
        "thresholds": {
            "mean_plus_2sd": thr_mean2sd,
            f"q{int(args.quantile*100)}": thr_q,
        },
        "table_path": str(Path(args.out_csv).resolve()),
        "notes": {
            "scheme_A": "thr_mean2sd = mean + 2*sd on Aβ- CN reference group",
            "scheme_B": f"thr_q = quantile({args.quantile}) on Aβ- CN reference group",
            "leakage_note": "For strict CV, compute thresholds within each fold's TRAIN split only (not on full master).",
        },
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # quick summary
    low_n = int(out_df["flag_low_n"].sum())
    print("saved:", args.out_csv)
    print("saved:", args.out_json)
    print("low_n_rois(<min_ref_n):", low_n)


if __name__ == "__main__":
    main()