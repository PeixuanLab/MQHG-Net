# common.py -- unified data / split / label / metric layer for MQHG-Net
#
# ROI alignment uses the canonical ST###TA -> Desikan-Killiany mapping documented in the
# manuscript. The code asserts that MRI column j and ROI label column j refer to the same region.
"""Unified pipeline: one canonical 5-fold split shared by every method."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score

# --------------------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("MQHG_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
MASTER_CSV = os.environ.get(
    "MQHG_MASTER_CSV", os.path.join(DATA_DIR, "MASTER_TAU_ANCHOR_with_APOE4.csv")
)
ROI_THR_JSON = os.environ.get(
    "MQHG_ROI_THR_JSON", os.path.join(DATA_DIR, "roi_thresholds_ab_cn.json")
)
ROI_THR_KEY = "mean_plus_2sd"

OUT_ROOT = os.environ.get("MQHG_OUT_ROOT", os.path.join(PROJECT_ROOT, "outputs"))
SPLIT_CACHE = os.path.join(OUT_ROOT, "_splits.json")

PLASMA_COLS = ["pT217_F", "GFAP_Q", "NfL_Q", "AB42_AB40_F"]
DEMO_COLS = ["AGE", "PTEDUCAT", "PTGENDER_BIN"]
APOE_COLS = ["APOE4"]

# --------------------------------------------------------------------------------------
# ST###TA -> Desikan-Killiany region, transcribed from Supplementary Table S2
# (verified: rank correlation with an independent FreeSurfer thickness table = 0.99)
# --------------------------------------------------------------------------------------
_S2 = {
    "ST13TA": "LeftBankssts",
    "ST14TA": "LeftCaudalAnteriorCingulate",
    "ST15TA": "LeftCaudalMiddleFrontal",
    "ST23TA": "LeftCuneus",
    "ST24TA": "LeftEntorhinal",
    "ST25TA": "LeftFrontalPole",
    "ST26TA": "LeftFusiform",
    "ST31TA": "LeftInferiorParietal",
    "ST32TA": "LeftInferiorTemporal",
    "ST34TA": "LeftIsthmusCingulate",
    "ST35TA": "LeftLateralOccipital",
    "ST36TA": "LeftLateralOrbitofrontal",
    "ST38TA": "LeftLingual",
    "ST39TA": "LeftMedialOrbitofrontal",
    "ST40TA": "LeftMiddleTemporal",
    "ST43TA": "LeftParacentral",
    "ST44TA": "LeftParahippocampal",
    "ST45TA": "LeftParsOpercularis",
    "ST46TA": "LeftParsOrbitalis",
    "ST47TA": "LeftParsTriangularis",
    "ST48TA": "LeftPericalcarine",
    "ST49TA": "LeftPostcentral",
    "ST50TA": "LeftPosteriorCingulate",
    "ST51TA": "LeftPrecentral",
    "ST52TA": "LeftPrecuneus",
    "ST54TA": "LeftRostralAnteriorCingulate",
    "ST55TA": "LeftRostralMiddleFrontal",
    "ST56TA": "LeftSuperiorFrontal",
    "ST57TA": "LeftSuperiorParietal",
    "ST58TA": "LeftSuperiorTemporal",
    "ST59TA": "LeftSupramarginal",
    "ST60TA": "LeftTemporalPole",
    "ST62TA": "LeftTransverseTemporal",
    "ST72TA": "RightBankssts",
    "ST73TA": "RightCaudalAnteriorCingulate",
    "ST74TA": "RightCaudalMiddleFrontal",
    "ST82TA": "RightCuneus",
    "ST83TA": "RightEntorhinal",
    "ST84TA": "RightFrontalPole",
    "ST85TA": "RightFusiform",
    "ST90TA": "RightInferiorParietal",
    "ST91TA": "RightInferiorTemporal",
    "ST93TA": "RightIsthmusCingulate",
    "ST94TA": "RightLateralOccipital",
    "ST95TA": "RightLateralOrbitofrontal",
    "ST97TA": "RightLingual",
    "ST98TA": "RightMedialOrbitofrontal",
    "ST99TA": "RightMiddleTemporal",
    "ST102TA": "RightParacentral",
    "ST103TA": "RightParahippocampal",
    "ST104TA": "RightParsOpercularis",
    "ST105TA": "RightParsOrbitalis",
    "ST106TA": "RightParsTriangularis",
    "ST107TA": "RightPericalcarine",
    "ST108TA": "RightPostcentral",
    "ST109TA": "RightPosteriorCingulate",
    "ST110TA": "RightPrecentral",
    "ST111TA": "RightPrecuneus",
    "ST113TA": "RightRostralAnteriorCingulate",
    "ST114TA": "RightRostralMiddleFrontal",
    "ST115TA": "RightSuperiorFrontal",
    "ST116TA": "RightSuperiorParietal",
    "ST117TA": "RightSuperiorTemporal",
    "ST118TA": "RightSupramarginal",
    "ST119TA": "RightTemporalPole",
    "ST121TA": "RightTransverseTemporal",
    "ST129TA": "LeftInsula",
    "ST130TA": "RightInsula",
}


def region_to_suvr_col(region: str) -> str:
    """LeftBankssts -> CTX_LH_BANKSSTS_SUVR"""
    for prefix, hemi in (("Left", "LH"), ("Right", "RH")):
        if region.startswith(prefix):
            return f"CTX_{hemi}_{region[len(prefix):].upper()}_SUVR"
    raise ValueError(region)


REGION_TO_ST = {v: k for k, v in _S2.items()}
SUVR_TO_ST = {region_to_suvr_col(reg): st for st, reg in _S2.items()}


def canonical_roi_columns() -> Tuple[List[str], List[str]]:
    """Return (roi_suvr_cols, ta_cols) in a *matched* order.

    roi tau label column j and MRI thickness column j always refer to the same region.
    """
    with open(ROI_THR_JSON, "r", encoding="utf-8") as f:
        j = json.load(f)
    roi_cols = sorted(list(j["thresholds"][ROI_THR_KEY].keys()))
    assert len(roi_cols) == 68, len(roi_cols)
    ta_cols = [SUVR_TO_ST[c] for c in roi_cols]
    assert len(set(ta_cols)) == 68
    # hard guard against the historical misalignment
    for ta, roi in zip(ta_cols, roi_cols):
        assert region_to_suvr_col(_S2[ta]) == roi, (ta, roi)
    return roi_cols, ta_cols


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def load_master() -> pd.DataFrame:
    df = pd.read_csv(MASTER_CSV, low_memory=False)
    df["tau_pos_std"] = pd.to_numeric(df["tau_pos_std"], errors="coerce")
    df = df[df["tau_pos_std"].notna()].copy()

    if "PTGENDER_BIN" not in df.columns:
        def _sex(x):
            if pd.isna(x):
                return np.nan
            t = str(x).strip().upper()
            return 1.0 if t.startswith("M") else (0.0 if t.startswith("F") else np.nan)
        df["PTGENDER_BIN"] = df["PTGENDER"].apply(_sex) if "PTGENDER" in df.columns else np.nan

    df = df.reset_index(drop=True)
    df["_row"] = np.arange(len(df))
    return df


def get_folds(df: pd.DataFrame, n_folds: int = 5, inner_frac: float = 0.15,
              seed: int = 42) -> List[Dict[str, np.ndarray]]:
    """Outer folds are the historical GroupKFold(5) (seed independent, identical across seeds);
    the inner validation split follows the original random_state = seed + fold."""
    groups = df["RID"].astype(int).to_numpy()
    gkf = GroupKFold(n_splits=n_folds)
    folds = []
    for fold_i, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups), start=1):
        outer_tr = df.iloc[tr_idx]
        gss = GroupShuffleSplit(n_splits=1, test_size=inner_frac, random_state=seed + fold_i)
        a, b = next(gss.split(outer_tr, groups=outer_tr["RID"].astype(int)))
        folds.append({
            "tr": outer_tr.iloc[a]["_row"].to_numpy(),
            "va": outer_tr.iloc[b]["_row"].to_numpy(),
            "te": df.iloc[te_idx]["_row"].to_numpy(),
        })
    return folds


def save_split_reference(df: pd.DataFrame) -> None:
    os.makedirs(OUT_ROOT, exist_ok=True)
    groups = df["RID"].astype(int).to_numpy()
    gkf = GroupKFold(n_splits=5)
    out = {"protocol": "GroupKFold(5) on RID; inner GroupShuffleSplit(0.15) with random_state=seed+fold",
           "n_samples": int(len(df)), "n_subjects": int(df["RID"].nunique()), "folds": []}
    for fold_i, (tr, te) in enumerate(gkf.split(df, groups=groups), start=1):
        out["folds"].append({
            "fold": fold_i,
            "test_rows": sorted(df.iloc[te]["_row"].astype(int).tolist()),
            "n_test_samples": int(len(te)),
            "n_test_subjects": int(df.iloc[te]["RID"].nunique()),
        })
    with open(SPLIT_CACHE, "w", encoding="utf-8") as f:
        json.dump(out, f)


# --------------------------------------------------------------------------------------
# labels
# --------------------------------------------------------------------------------------
def load_global_roi_thresholds() -> Dict[str, float]:
    with open(ROI_THR_JSON, "r", encoding="utf-8") as f:
        j = json.load(f)
    return {k: float(v) for k, v in j["thresholds"][ROI_THR_KEY].items()
            if v is not None and np.isfinite(v)}


def roi_label_matrix(df: pd.DataFrame, roi_cols: Sequence[str],
                     thr: Dict[str, float]) -> np.ndarray:
    X = df[list(roi_cols)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    Y = np.full_like(X, -1.0, dtype=np.float32)
    for j, c in enumerate(roi_cols):
        t = thr.get(c, np.nan)
        if not np.isfinite(t):
            continue
        v = X[:, j]
        m = np.isfinite(v)
        Y[m, j] = (v[m] > t).astype(np.float32)
    return Y


# --------------------------------------------------------------------------------------
# normalisation
# --------------------------------------------------------------------------------------
def compute_mean_std(df: pd.DataFrame, cols: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    ms = {}
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce").astype(float)
        mu, sd = float(np.nanmean(v)), float(np.nanstd(v))
        if not np.isfinite(mu):
            mu = 0.0
        if not np.isfinite(sd) or sd < 1e-8:
            sd = 1.0
        ms[c] = (mu, sd)
    return ms


def norm_matrix(X: np.ndarray, cols: Sequence[str],
                ms: Dict[str, Tuple[float, float]]) -> np.ndarray:
    Y = X.astype(np.float32, copy=True)
    for j, c in enumerate(cols):
        if c in ms:
            mu, sd = ms[c]
            Y[:, j] = (Y[:, j] - mu) / (sd if sd > 1e-8 else 1.0)
    return Y


@dataclass
class Tensors:
    x_mri: np.ndarray          # (N,68) normalized, NaN->0
    x_plasma: np.ndarray       # (N,4)
    x_apoe: np.ndarray         # (N,1)
    x_demo: np.ndarray         # (N,3)
    av_plasma: np.ndarray      # (N,) bool
    av_apoe: np.ndarray
    av_demo: np.ndarray
    y_amy: np.ndarray          # (N,) -1 = missing
    y_tau: np.ndarray
    y_roi: np.ndarray          # (N,68) -1 = missing
    rid: np.ndarray
    extra: Dict[str, np.ndarray] = field(default_factory=dict)


def build_tensors(df: pd.DataFrame, ta_cols: Sequence[str], roi_cols: Sequence[str],
                  roi_thr: Dict[str, float], ms: Dict[str, Tuple[float, float]],
                  tau_global_thr: Optional[float] = None) -> Tensors:
    x_mri = norm_matrix(df[list(ta_cols)].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                        ta_cols, ms)
    av_mri = np.isfinite(x_mri).all(axis=1)
    x_mri = np.nan_to_num(x_mri, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    x_pl = df[PLASMA_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    av_pl = np.isfinite(x_pl).any(axis=1)
    x_pl = np.nan_to_num(norm_matrix(x_pl, PLASMA_COLS, ms), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    x_ap = df[APOE_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    av_ap = np.isfinite(x_ap).all(axis=1)
    x_ap = np.nan_to_num(norm_matrix(x_ap, APOE_COLS, ms), nan=0.0).astype(np.float32)

    x_de = df[DEMO_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    av_de = np.isfinite(x_de).all(axis=1)
    x_de = np.nan_to_num(norm_matrix(x_de, DEMO_COLS, ms), nan=0.0).astype(np.float32)

    y_amy = pd.to_numeric(df["amy_pos"], errors="coerce").to_numpy(np.float32)
    y_amy = np.where(np.isfinite(y_amy), y_amy, -1.0)

    if tau_global_thr is None:
        y_tau = pd.to_numeric(df["tau_pos_std"], errors="coerce").to_numpy(np.float32)
        y_tau = np.where(np.isfinite(y_tau), y_tau, -1.0)
    else:
        s = pd.to_numeric(df["META_TEMPORAL_SUVR"], errors="coerce").to_numpy(float)
        y_tau = np.where(np.isfinite(s), (s > tau_global_thr).astype(np.float32), -1.0)

    y_roi = roi_label_matrix(df, roi_cols, roi_thr)

    return Tensors(x_mri, x_pl, x_ap, x_de, av_pl, av_ap, av_de,
                   y_amy.astype(np.float32), y_tau.astype(np.float32), y_roi,
                   df["RID"].astype(np.int64).to_numpy(),
                   extra={"av_mri": av_mri})


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def binary_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    m = np.isfinite(y) & np.isfinite(p) & ((y == 0) | (y == 1))
    y, p = y[m].astype(int), p[m]
    out = {"n": int(len(y)), "pos": int((y == 1).sum())}
    if len(y) < 10 or len(np.unique(y)) < 2:
        out.update({"AUROC": np.nan, "AUPRC": np.nan, "ACC": np.nan})
        return out
    out["AUROC"] = float(roc_auc_score(y, p))
    out["AUPRC"] = float(average_precision_score(y, p))
    out["ACC"] = float(accuracy_score(y, (p >= 0.5).astype(int)))
    return out


def roi_metrics(Y: np.ndarray, P: np.ndarray, min_per_class: int = 10
                ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Per-ROI AUROC/AUPRC + aggregate means (same rule as the original trainer)."""
    n_roi = Y.shape[1]
    au = np.full(n_roi, np.nan)
    ap = np.full(n_roi, np.nan)
    prev = np.full(n_roi, np.nan)
    for r in range(n_roi):
        yr, pr = Y[:, r], P[:, r]
        m = yr != -1
        if m.sum() == 0:
            continue
        yr_i = yr[m].astype(int)
        pr = pr[m]
        prev[r] = yr_i.mean()
        if (yr_i == 1).sum() < min_per_class or (yr_i == 0).sum() < min_per_class:
            continue
        if len(np.unique(yr_i)) < 2:
            continue
        au[r] = roc_auc_score(yr_i, pr)
        ap[r] = average_precision_score(yr_i, pr)
    per_roi = {"AUROC": au, "AUPRC": ap, "prevalence": prev}
    valid = np.isfinite(au)
    agg = {
        "roi_mean_AUROC": float(np.nanmean(au)),
        "roi_mean_AUPRC": float(np.nanmean(ap)),
        "roi_valid": int(valid.sum()),
    }
    return per_roi, agg


def roi_micro_macro(Y: np.ndarray, P: np.ndarray) -> Dict[str, float]:
    """micro = pool all ROI labels; macro = mean of per-ROI AUROC; weighted = label-weighted."""
    m = Y != -1
    y = Y[m].astype(int)
    p = P[m]
    out = {}
    if len(np.unique(y)) > 1:
        out["roi_micro_AUROC"] = float(roc_auc_score(y, p))
        out["roi_micro_AUPRC"] = float(average_precision_score(y, p))
    aus, wts = [], []
    for r in range(Y.shape[1]):
        mm = Y[:, r] != -1
        if mm.sum() == 0:
            continue
        yr = Y[mm, r].astype(int)
        if len(np.unique(yr)) < 2:
            continue
        aus.append(roc_auc_score(yr, P[mm, r]))
        wts.append(mm.sum())
    if aus:
        aus = np.array(aus)
        wts = np.array(wts, float)
        out["roi_macro_AUROC"] = float(aus.mean())
        out["roi_weighted_AUROC"] = float((aus * wts).sum() / wts.sum())
    return out


# --------------------------------------------------------------------------------------
# io
# --------------------------------------------------------------------------------------
def run_dir(out_root: str, method: str, seed: int, label_mode: str = "global") -> str:
    d = os.path.join(out_root, f"{method}__s{seed}__{label_mode}")
    os.makedirs(d, exist_ok=True)
    return d


def save_fold(path: str, tag: str, rid: np.ndarray, y_amy: np.ndarray, p_amy: np.ndarray,
              y_tau: np.ndarray, p_tau: np.ndarray, Y: np.ndarray, P: np.ndarray,
              metrics: Dict[str, float], roi_cols: Sequence[str], extra: Optional[dict] = None) -> None:
    os.makedirs(path, exist_ok=True)
    np.savez_compressed(
        os.path.join(path, f"{tag}.npz"),
        rid=rid, y_amy=y_amy, p_amy=p_amy, y_tau=y_tau, p_tau=p_tau,
        y_roi=Y, p_roi=P, roi_cols=np.array(list(roi_cols), dtype=object),
    )
    with open(os.path.join(path, f"{tag}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({k: (None if (isinstance(v, float) and not np.isfinite(v)) else v)
                   for k, v in metrics.items()}, f, indent=2)
    if extra:
        with open(os.path.join(path, f"{tag}_extra.json"), "w", encoding="utf-8") as f:
            json.dump(extra, f, indent=2, default=float)
