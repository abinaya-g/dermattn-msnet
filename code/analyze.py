import json, glob, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

R = os.path.dirname(os.path.abspath(__file__))
O = R + "/kout/out"
A = R + "/analysis"
os.makedirs(A, exist_ok=True)
C = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SEEDS = [42, 1, 2]
meta = pd.read_csv(O + "/ham_split.csv")
Y = meta.label.values
LES = meta.lesion_id.values
FINAL = json.load(open(O + "/loss_selection.json"))["selected"]


def load(name):
    z = np.load(f"{O}/{name}.npz")
    d = {k: z[k] for k in z.files}
    d["cfg"] = json.load(open(f"{O}/{name}.json"))
    return d


def conf_w(y, p, w=None):
    return np.bincount(y * 7 + p, weights=w, minlength=49).reshape(7, 7)


def cm_metrics(cm):
    tp = np.diag(cm)
    t = cm.sum(1)
    pr = cm.sum(0)
    n = cm.sum()
    rec = np.divide(tp, t, out=np.zeros(7), where=t > 0)
    prec = np.divide(tp, pr, out=np.zeros(7), where=pr > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(7), where=(prec + rec) > 0)
    c = tp.sum()
    mcc_den = np.sqrt((n * n - (pr ** 2).sum()) * (n * n - (t ** 2).sum()))
    po = c / n
    pe = (pr * t).sum() / n / n
    return dict(acc=po, ba=rec.mean(), mf1=f1.mean(), mcc=(c * n - (pr * t).sum()) / mcc_den,
                kappa=(po - pe) / (1 - pe), mel_rec=rec[4], mel_prec=prec[4],
                wf1=(f1 * t).sum() / n), rec, prec, f1


def full_metrics(y, p):
    pred = p.argmax(1)
    m, rec, prec, f1 = cm_metrics(conf_w(y, pred))
    m["auc"] = roc_auc_score(y, p, multi_class="ovr", average="macro")
    Yb = np.eye(7)[y]
    m["prauc"] = average_precision_score(Yb, p, average="macro")
    m["mprec"] = prec.mean()
    for i, c in enumerate(C):
        m["rec_" + c], m["prec_" + c], m["f1_" + c] = rec[i], prec[i], f1[i]
    return m


def ece(conf, correct, bins=10):
    e = 0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def lesion_boot(runs_probs, yv, les, B=1000, seed=0, with_auc=False):
    """Lesion-level bootstrap of the seed-averaged metric. runs_probs: list of (n,7) arrays.
    returns dict metric -> (point, lo, hi) and the raw replicate arrays."""
    rng = np.random.default_rng(seed)
    ul, inv = np.unique(les, return_inverse=True)
    nl = len(ul)
    preds = [p.argmax(1) for p in runs_probs]
    keys = ["acc", "ba", "mf1", "mcc", "mel_rec"]
    reps = {k: [] for k in keys}
    for b in range(B):
        cnt = np.bincount(rng.integers(0, nl, nl), minlength=nl)
        w = cnt[inv].astype(float)
        vals = [cm_metrics(conf_w(yv, pr, w))[0] for pr in preds]
        for k in keys:
            reps[k].append(np.mean([v[k] for v in vals]))
    out = {}
    pts = [cm_metrics(conf_w(yv, pr))[0] for pr in preds]
    for k in keys:
        out[k] = (float(np.mean([v[k] for v in pts])), float(np.percentile(reps[k], 2.5)), float(np.percentile(reps[k], 97.5)))
    return out, {k: np.array(v) for k, v in reps.items()}


def agg(rows):
    df = pd.DataFrame(rows)
    return df.mean(), df.std(ddof=1)


if __name__ == "__main__":
    res = {}
    # ------------------------------------------------------------ phase 1: imbalance strategies
    rows = []
    for l in ["ce", "invfreq", "sqrtinv", "focal", "cb", "oversample"]:
        ms = []
        for s in SEEDS:
            d = load(f"proposed__{l}_s{s}")
            yt = Y[d["test_idx"]]
            m = full_metrics(yt, d["test_tta"])
            m["val_mf1"] = d["cfg"]["s2_best_val_f1"]
            ms.append(m)
        mu, sd = agg(ms)
        rows.append(dict(loss=l, **{k: f"{mu[k]:.4f} ± {sd[k]:.4f}" for k in ["val_mf1", "acc", "ba", "mf1", "mcc", "auc", "mel_rec", "prec_df", "rec_df", "prec_vasc", "rec_vasc"]}))
        res.setdefault("loss_mu", {})[l] = mu.to_dict()
        res.setdefault("loss_sd", {})[l] = sd.to_dict()
    pd.DataFrame(rows).to_csv(A + "/t_imbalance.csv", index=False)

    # ------------------------------------------------------------ phase 2: models
    names = ["proposed", "base_effnetv2b0", "base_cbam_effnetv2b0", "base_resnet50", "base_seresnet50",
             "base_densenet121", "base_mobilenetv3", "base_deit_s", "base_swin_t",
             "abl_no_ms", "abl_no_ca", "abl_no_sa", "abl_no_attn", "abl_gap_only", "abl_cbam_ca"]
    lat = pd.read_csv(O + "/latency.csv").set_index("model")
    runs = {}
    for v in names:
        runs[v] = [load(f"{v}__final_s{s}") for s in SEEDS]
    yt = Y[runs["proposed"][0]["test_idx"]]
    lt = LES[runs["proposed"][0]["test_idx"]]
    rows, mres = [], {}
    for v in names:
        ms = []
        for d in runs[v]:
            ms.append(full_metrics(yt, d["test_tta"]))
        mu, sd = agg(ms)
        ms_nt = [full_metrics(yt, d["test"]) for d in runs[v]]
        mu_nt, sd_nt = agg(ms_nt)
        mres[v] = dict(mu=mu.to_dict(), sd=sd.to_dict(), mu_nt=mu_nt.to_dict(), sd_nt=sd_nt.to_dict(),
                       per_seed=ms, params=runs[v][0]["cfg"]["params"],
                       s1_val=[d["cfg"]["s1_best_val_f1"] for d in runs[v]],
                       s2_val=[d["cfg"]["s2_best_val_f1"] for d in runs[v]],
                       epochs=[len([h for h in d["cfg"]["history"] if h["stage"] == 2]) for d in runs[v]],
                       minutes=[d["cfg"]["train_minutes"] for d in runs[v]])
        row = dict(model=v, params_M=runs[v][0]["cfg"]["params"] / 1e6, gmacs=lat.loc[v, "gmacs"] if v in lat.index else np.nan)
        for k in ["acc", "ba", "mf1", "mcc", "auc", "mel_rec"]:
            row[k] = f"{mu[k]*100 if k not in ('mcc','auc') else mu[k]:.2f} ± {sd[k]*100 if k not in ('mcc','auc') else sd[k]:.2f}" if k not in ("mcc", "auc") else f"{mu[k]:.4f} ± {sd[k]:.4f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(A + "/t_models.csv", index=False)
    res["models"] = {v: {k: mres[v][k] for k in ["mu", "sd", "mu_nt", "sd_nt", "params", "s1_val", "s2_val", "epochs", "minutes"]} for v in names}

    # lesion-level bootstrap CIs, seed-averaged, for every model
    ci = {}
    reps_all = {}
    for v in names:
        o, rp = lesion_boot([d["test_tta"] for d in runs[v]], yt, lt, B=1000, seed=7)
        ci[v] = o
        reps_all[v] = rp
    res["ci"] = ci
    # paired differences vs proposed
    pdiff = {}
    for v in names[1:]:
        pdiff[v] = {}
        for k in ["acc", "mf1", "ba", "mel_rec"]:
            dlt = reps_all["proposed"][k] - reps_all[v][k]
            pdiff[v][k] = dict(diff=float(ci["proposed"][k][0] - ci[v][k][0]), lo=float(np.percentile(dlt, 2.5)),
                               hi=float(np.percentile(dlt, 97.5)), p=float(2 * min((dlt <= 0).mean(), (dlt >= 0).mean())))
    res["paired"] = pdiff
    # image-level bootstrap for comparison (proposed, seed-averaged)
    rng = np.random.default_rng(3)
    ii = []
    preds = [d["test_tta"].argmax(1) for d in runs["proposed"]]
    for b in range(1000):
        idx = rng.integers(0, len(yt), len(yt))
        ii.append(np.mean([cm_metrics(conf_w(yt[idx], pr[idx]))[0]["mf1"] for pr in preds]))
    res["image_boot_mf1"] = [float(np.percentile(ii, 2.5)), float(np.percentile(ii, 97.5))]

    # ------------------------------------------------------------ class-wise calibration (proposed, pooled seeds)
    cal = {}
    for v in ["proposed", "base_effnetv2b0"]:
        P = np.concatenate([d["test_tta"] for d in runs[v]])
        yy = np.tile(yt, len(SEEDS))
        cc = {"overall_ece": float(np.mean([ece(d["test_tta"].max(1), (d["test_tta"].argmax(1) == yt).astype(float)) for d in runs[v]]))}
        cc["overall_ece_notta"] = float(np.mean([ece(d["test"].max(1), (d["test"].argmax(1) == yt).astype(float)) for d in runs[v]]))
        for i, c in enumerate(C):
            # per-seed class-wise ECE: one-vs-rest probability of class c
            es, briers = [], []
            for d in runs[v]:
                pk = d["test_tta"][:, i]
                tk = (yt == i).astype(float)
                es.append(ece(pk, tk))
                briers.append(((pk - tk) ** 2).mean())
            # confidence-based: among predictions of class c
            ec = []
            for d in runs[v]:
                m = d["test_tta"].argmax(1) == i
                ec.append(ece(d["test_tta"].max(1)[m], (yt[m] == i).astype(float)) if m.sum() > 0 else np.nan)
            cc[c] = dict(ece_ovr=float(np.mean(es)), ece_pred=float(np.nanmean(ec)), brier=float(np.mean(briers)),
                         n_pred=float(np.mean([(d["test_tta"].argmax(1) == i).sum() for d in runs[v]])))
        cal[v] = cc
    res["calibration"] = cal

    # ------------------------------------------------------------ melanoma analysis
    mel = {}
    for v in ["proposed", "base_effnetv2b0"]:
        cms = np.mean([conf_w(yt, d["test_tta"].argmax(1)) for d in runs[v]], 0)
        sens90, sens95 = [], []
        for d in runs[v]:
            from sklearn.metrics import roc_curve
            fpr, tpr, _ = roc_curve(yt == 4, d["test_tta"][:, 4])
            sens90.append(float(np.interp(0.10, fpr, tpr)))
            sens95.append(float(np.interp(0.05, fpr, tpr)))
        mel[v] = dict(row=(cms[4] / cms[4].sum()).tolist(), col=(cms[:, 4] / cms[:, 4].sum()).tolist(),
                      sens_at_spec90=[float(np.mean(sens90)), float(np.std(sens90, ddof=1))],
                      sens_at_spec95=[float(np.mean(sens95)), float(np.std(sens95, ddof=1))],
                      mel_auc=float(np.mean([roc_auc_score(yt == 4, d["test_tta"][:, 4]) for d in runs[v]])))
    res["melanoma"] = mel

    # ------------------------------------------------------------ duplicate sensitivity
    dup = pd.read_csv(O + "/dup_test_train.csv")
    ti = runs["proposed"][0]["test_idx"]
    flag = dict(zip(dup.image, dup.nn_cos))
    cos = np.array([flag[i] for i in meta.image_id.values[ti]])
    keep = cos < 0.95
    ds = {}
    for v in ["proposed", "base_effnetv2b0"]:
        full = [cm_metrics(conf_w(yt, d["test_tta"].argmax(1)))[0] for d in runs[v]]
        sub = [cm_metrics(conf_w(yt[keep], d["test_tta"].argmax(1)[keep]))[0] for d in runs[v]]
        ds[v] = dict(n_removed=int((~keep).sum()), full_acc=float(np.mean([m["acc"] for m in full])), full_mf1=float(np.mean([m["mf1"] for m in full])),
                     sub_acc=float(np.mean([m["acc"] for m in sub])), sub_mf1=float(np.mean([m["mf1"] for m in sub])))
    res["dup_sensitivity"] = ds
    # accuracy on flagged vs unflagged
    res["dup_flagged_acc"] = float(np.mean([(d["test_tta"].argmax(1)[~keep] == yt[~keep]).mean() for d in runs["proposed"]]))

    # ------------------------------------------------------------ TTA
    res["tta"] = {v: dict(with_tta=mres[v]["mu"], without=mres[v]["mu_nt"]) for v in ["proposed", "base_effnetv2b0"]}
    # paired TTA effect (lesion bootstrap) on macro-F1 and accuracy for proposed
    o_nt, rp_nt = lesion_boot([d["test"] for d in runs["proposed"]], yt, lt, B=1000, seed=7)
    res["tta_ci_without"] = o_nt
    dl = reps_all["proposed"]["mf1"] - rp_nt["mf1"]
    res["tta_paired_mf1"] = dict(diff=float(ci["proposed"]["mf1"][0] - o_nt["mf1"][0]), lo=float(np.percentile(dl, 2.5)), hi=float(np.percentile(dl, 97.5)))
    dl = reps_all["proposed"]["acc"] - rp_nt["acc"]
    res["tta_paired_acc"] = dict(diff=float(ci["proposed"]["acc"][0] - o_nt["acc"][0]), lo=float(np.percentile(dl, 2.5)), hi=float(np.percentile(dl, 97.5)))

    # ------------------------------------------------------------ stage 1 vs stage 2 (test)
    s1 = {}
    for v in ["proposed", "base_effnetv2b0"]:
        s1[v] = [full_metrics(yt, d["test_s1"]) for d in runs[v]]
        s1[v] = {k: float(np.mean([m[k] for m in s1[v]])) for k in ["acc", "ba", "mf1", "mcc", "auc"]}
    res["stage1_test"] = s1

    # ------------------------------------------------------------ external
    ext = pd.read_csv(O + "/external.csv")
    ye, le = ext.label.values, ext.lesion_id.values
    er = {}
    for v in ["proposed", "base_effnetv2b0", "base_cbam_effnetv2b0", "base_resnet50", "base_seresnet50", "base_densenet121", "base_mobilenetv3", "base_deit_s", "base_swin_t"]:
        ms = [full_metrics(ye, d["ext_tta"]) for d in runs[v]]
        mu, sd = agg(ms)
        er[v] = dict(mu=mu.to_dict(), sd=sd.to_dict())
    res["external"] = er
    # lesion bootstrap for external (proposed vs base)
    eci = {}
    for v in ["proposed", "base_effnetv2b0"]:
        eci[v], _ = lesion_boot([d["ext_tta"] for d in runs[v]], ye, le, B=500, seed=11)
    res["external_ci"] = eci
    res["external_conf"] = {v: np.mean([conf_w(ye, d["ext_tta"].argmax(1)) for d in runs[v]], 0).tolist() for v in ["proposed", "base_effnetv2b0"]}

    # ------------------------------------------------------------ folds
    fo = {}
    for v in ["proposed", "base_effnetv2b0"]:
        ms = []
        for k in range(5):
            d = load(f"{v}__fold{k}_s42")
            ms.append(full_metrics(Y[d["test_idx"]], d["test_tta"]))
        mu, sd = agg(ms)
        fo[v] = dict(mu=mu.to_dict(), sd=sd.to_dict(), per_fold=[{k: m[k] for k in ["acc", "mf1", "ba", "mel_rec"]} for m in ms])
    res["folds"] = fo

    # ------------------------------------------------------------ grad-cam statistics
    gc = {}
    for v in ["proposed", "base_effnetv2b0"]:
        ins = np.mean([d["cam_inside"] for d in runs[v]], 0)
        fr = runs[v][0]["mask_frac"]
        gc[v] = dict(inside=[float(np.mean([d["cam_inside"].mean() for d in runs[v]])), float(np.std([d["cam_inside"].mean() for d in runs[v]], ddof=1))],
                     point=[float(np.mean([d["cam_point"].mean() for d in runs[v]])), float(np.std([d["cam_point"].mean() for d in runs[v]], ddof=1))],
                     mask_frac=float(fr.mean()),
                     ratio=float(np.mean([np.mean(d["cam_inside"] / np.maximum(d["mask_frac"], 1e-6)) for d in runs[v]])),
                     by_class_inside={c: float(np.mean([d["cam_inside"][yt == i].mean() for d in runs[v]])) for i, c in enumerate(C)},
                     correct_inside=float(np.mean([d["cam_inside"][d["cam_pred"] == yt].mean() for d in runs[v]])),
                     wrong_inside=float(np.mean([d["cam_inside"][d["cam_pred"] != yt].mean() for d in runs[v]])))
    res["gradcam"] = gc

    # ------------------------------------------------------------ test per-class table (proposed)
    res["test_class_counts"] = np.bincount(yt, minlength=7).tolist()
    json.dump(res, open(A + "/results.json", "w"), indent=1, default=float)
    print("ok")
