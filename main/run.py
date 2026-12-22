# run.py -- MQHG-Net main-model training and evaluation on the canonical 5-fold split.

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import nets as N


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def masked_bce(logits, targets, pos_weight=None, missing=-1.0):
    m = targets != missing
    if m.sum() == 0:
        return logits.sum() * 0.0
    fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    return fn(logits[m], targets[m])


def multilabel_masked_bce(logits, targets, pos_weight_vec=None, missing=-1.0):
    m = targets != missing
    if m.sum() == 0:
        return logits.sum() * 0.0
    fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight_vec, reduction="none")
    loss = fn(logits, targets.clamp(min=0.0))
    return loss[m].mean()


def pos_weight_binary(y: np.ndarray) -> torch.Tensor:
    y = y[(y == 0) | (y == 1)]
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    return torch.tensor([neg / max(pos, 1)], dtype=torch.float32)


def pos_weight_vec(Y: np.ndarray) -> torch.Tensor:
    w = []
    for r in range(Y.shape[1]):
        yr = Y[:, r]
        yr = yr[(yr == 0) | (yr == 1)]
        p, n = int((yr == 1).sum()), int((yr == 0).sum())
        w.append(n / max(p, 1))
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict(model: nn.Module, T: C.Tensors, idx: np.ndarray, bs: int = 256
            ) -> Dict[str, np.ndarray]:
    model.eval()
    pa, pt, pr = [], [], []
    for s in range(0, len(idx), bs):
        b = np.arange(s, min(s + bs, len(idx)))
        i = idx[b]
        out = model(
            torch.from_numpy(T.x_mri[i]), torch.from_numpy(T.x_plasma[i]),
            torch.from_numpy(T.x_apoe[i]), torch.from_numpy(T.x_demo[i]),
            avail_plasma=torch.from_numpy(T.av_plasma[i]),
            avail_apoe=torch.from_numpy(T.av_apoe[i]),
            avail_demo=torch.from_numpy(T.av_demo[i]),
        )
        pa.append(torch.sigmoid(out["amy_logit"]).numpy())
        pt.append(torch.sigmoid(out["tau_global_logit"]).numpy())
        pr.append(torch.sigmoid(out["tau_roi_logits"]).numpy())
    return {"p_amy": np.concatenate(pa), "p_tau": np.concatenate(pt),
            "p_roi": np.concatenate(pr)}


def evaluate(T: C.Tensors, idx: np.ndarray, pred: Dict[str, np.ndarray],
             roi_cols) -> Dict[str, float]:
    m = {"amy": C.binary_metrics(T.y_amy[idx], pred["p_amy"]),
         "tau": C.binary_metrics(T.y_tau[idx], pred["p_tau"])}
    out = {
        "amy_AUROC": m["amy"]["AUROC"], "amy_AUPRC": m["amy"]["AUPRC"],
        "amy_ACC": m["amy"]["ACC"], "amy_n": m["amy"]["n"], "amy_pos": m["amy"]["pos"],
        "tau_AUROC": m["tau"]["AUROC"], "tau_AUPRC": m["tau"]["AUPRC"],
        "tau_ACC": m["tau"]["ACC"], "tau_n": m["tau"]["n"], "tau_pos": m["tau"]["pos"],
    }
    per_roi, agg = C.roi_metrics(T.y_roi[idx], pred["p_roi"])
    out.update({"roi_mean_AUROC": agg["roi_mean_AUROC"], "roi_mean_AUPRC": agg["roi_mean_AUPRC"],
                "roi_valid": agg["roi_valid"]})
    out.update(C.roi_micro_macro(T.y_roi[idx], pred["p_roi"]))
    return out, per_roi


# --------------------------------------------------------------------------------------
def train_nn(seed: int, out_dir: str,
             folds: List[dict], T: C.Tensors, roi_cols, cfg: N.Cfg,
             epochs: int, patience: int, lr: float, wd: float, bs: int,
             fold_no: int = 1, verbose: bool = True, aux_info: dict = None,
             save_model: bool = False) -> Dict[str, float]:
    aux_info = aux_info or {}
    torch.set_num_threads(int(os.environ.get("N_THREADS", "4")))
    all_metrics = []

    for kk, f in enumerate(folds, start=fold_no):
        k = kk
        tr, va, te = f["tr"], f["va"], f["te"]
        set_seed(seed * 1000 + k)

        model = N.HypergraphNet(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        pw_g = pos_weight_binary(T.y_tau[tr])
        pw_roi = pos_weight_vec(T.y_roi[tr])

        best, bad = None, 0
        for ep in range(1, epochs + 1):
            model.train()
            perm = np.random.permutation(len(tr))
            for s in range(0, len(tr), bs):
                i = tr[perm[s:s + bs]]
                out = model(
                    torch.from_numpy(T.x_mri[i]), torch.from_numpy(T.x_plasma[i]),
                    torch.from_numpy(T.x_apoe[i]), torch.from_numpy(T.x_demo[i]),
                    avail_plasma=torch.from_numpy(T.av_plasma[i]),
                    avail_apoe=torch.from_numpy(T.av_apoe[i]),
                    avail_demo=torch.from_numpy(T.av_demo[i]),
                )
                loss = (masked_bce(out["amy_logit"], torch.from_numpy(T.y_amy[i]))
                        + masked_bce(out["tau_global_logit"], torch.from_numpy(T.y_tau[i]), pw_g)
                        + multilabel_masked_bce(out["tau_roi_logits"],
                                                torch.from_numpy(T.y_roi[i]), pw_roi))
                opt.zero_grad()
                loss.backward()
                opt.step()

            vpred = predict(model, T, va)
            vm, _ = evaluate(T, va, vpred, roi_cols)
            key = vm["roi_mean_AUPRC"]
            if not np.isfinite(key):
                key = -1.0
            if best is None or key > best["key"]:
                best = {"key": float(key), "ep": ep,
                        "state": {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}}
                bad = 0
            else:
                bad += 1
            if bad >= patience:
                break

        model.load_state_dict(best["state"])
        pred = predict(model, T, te)
        met, per_roi = evaluate(T, te, pred, roi_cols)
        met["best_epoch"] = best["ep"]
        all_metrics.append(met)

        vpred = predict(model, T, va)
        np.savez_compressed(os.path.join(out_dir, f"fold{k}_val.npz"),
                            rid=T.rid[va], y_amy=T.y_amy[va], p_amy=vpred["p_amy"],
                            y_tau=T.y_tau[va], p_tau=vpred["p_tau"])
        with open(os.path.join(out_dir, f"fold{k}_aux.json"), "w", encoding="utf-8") as fh:
            json.dump({"n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                       "best_epoch": int(best["ep"]), "val_key": float(best["key"]),
                       "labels": aux_info, "val_rids": sorted(set(T.rid[va].tolist()))}, fh)
        if save_model:
            torch.save({"state_dict": model.state_dict(), "method": "mqhg_sharp",
                        "cfg": cfg.__dict__, "labels": aux_info, "best_epoch": int(best["ep"])},
                       os.path.join(out_dir, f"fold{k}_best.pt"))

        C.save_fold(out_dir, f"fold{k}", T.rid[te], T.y_amy[te], pred["p_amy"],
                    T.y_tau[te], pred["p_tau"], T.y_roi[te], pred["p_roi"],
                    met, roi_cols,
                    extra={"best_epoch": best["ep"], "val_key": best["key"],
                           "per_roi_AUROC": {c: (None if not np.isfinite(v) else float(v))
                                             for c, v in zip(roi_cols, per_roi["AUROC"])},
                           "per_roi_AUPRC": {c: (None if not np.isfinite(v) else float(v))
                                             for c, v in zip(roi_cols, per_roi["AUPRC"])}})
        if verbose:
            print(f"[mqhg_sharp s{seed}] fold{k} "
                  f"amy_AUROC={met['amy_AUROC']:.4f} tau_AUROC={met['tau_AUROC']:.4f} "
                  f"roi_AUPRC={met['roi_mean_AUPRC']:.4f} (ep={best['ep']})", flush=True)
    return all_metrics


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", default=C.OUT_ROOT)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--n-query", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-hg-layers", type=int, default=1)
    ap.add_argument("--save-model", action="store_true", help="dump fold-wise best weights")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    df = C.load_master()
    roi_cols, ta_cols = C.canonical_roi_columns()
    folds_all = C.get_folds(df, seed=a.seed)
    want = [int(x) for x in a.folds.split(",")]
    folds = [folds_all[k - 1] for k in want]

    out_dir = C.run_dir(a.out_root, "mqhg_sharp", a.seed, "global")
    roi_thr = C.load_global_roi_thresholds()

    cfg = N.Cfg(n_roi=68, n_query=a.n_query, d_model=a.d_model,
                n_hg_layers=a.n_hg_layers, d_plasma_in=len(C.PLASMA_COLS))

    all_metrics = []
    for k, f in zip(want, folds):
        tr_df = df.iloc[f["tr"]]

        ms = C.compute_mean_std(tr_df, ta_cols + C.PLASMA_COLS + C.APOE_COLS + C.DEMO_COLS)
        T = C.build_tensors(df, ta_cols, roi_cols, roi_thr, ms)

        sub_folds = [f]
        aux = {"mean_std": {k: [float(v[0]), float(v[1])] for k, v in ms.items()},
               "roi_thr": {k: float(v) for k, v in roi_thr.items()}}

        met = train_nn(a.seed, out_dir, sub_folds, T, roi_cols,
                       cfg, a.epochs, a.patience, a.lr, a.wd, a.bs,
                       fold_no=k, verbose=not a.quiet, aux_info=aux,
                       save_model=a.save_model)
        for m in met:
            m["fold"] = k
        all_metrics.extend(met)

    keys = [k for k in all_metrics[0] if k not in ("fold", "best_epoch")]
    summary = {}
    for k in keys:
        v = np.array([m.get(k, np.nan) for m in all_metrics], dtype=float)
        if np.all(~np.isfinite(v)):
            continue
        summary[k] = [float(np.nanmean(v)), float(np.nanstd(v, ddof=0))]
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"method": "mqhg_sharp", "seed": a.seed,
                   "n_folds": len(all_metrics), "folds": want,
                   "metrics": summary,
                   "elapsed_sec": round(time.time() - t0, 1)}, f, indent=2)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"method": "mqhg_sharp", "seed": a.seed,
                   "cfg": cfg.__dict__, "lr": a.lr, "wd": a.wd, "bs": a.bs,
                   "epochs": a.epochs, "patience": a.patience,
                   "n_samples": int(len(df)), "n_subjects": int(df["RID"].nunique()),
                   "roi_cols": roi_cols, "ta_cols": ta_cols}, f, indent=2)
    print(f"[DONE] mqhg_sharp s{a.seed} -> {out_dir}  "
          f"({summary.get('amy_AUROC')} / {summary.get('tau_AUROC')})  "
          f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
