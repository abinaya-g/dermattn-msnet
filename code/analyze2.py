from analyze import *
import json
res = json.load(open(A + "/results.json"))
runs = {v: [load(f"{v}__final_s{s}") for s in SEEDS] for v in ["proposed", "base_effnetv2b0"]}
yt = Y[runs["proposed"][0]["test_idx"]]; lt = LES[runs["proposed"][0]["test_idx"]]
out = {}
# per-class mean/SD
for v in runs:
    ms = [full_metrics(yt, d["test_tta"]) for d in runs[v]]
    mu, sd = agg(ms)
    out[v + "_perclass"] = {c: {k: [float(mu[f"{k}_{c}"]), float(sd[f"{k}_{c}"])] for k in ["prec", "rec", "f1"]} for c in C}
# lesion-level CIs for per-class recall / precision / F1 (seed-averaged)
rng = np.random.default_rng(5); ul, inv = np.unique(lt, return_inverse=True); nl = len(ul)
preds = [d["test_tta"].argmax(1) for d in runs["proposed"]]
rep = {c: {"rec": [], "prec": [], "f1": []} for c in C}
for b in range(1000):
    w = np.bincount(rng.integers(0, nl, nl), minlength=nl)[inv].astype(float)
    cms = [cm_metrics(conf_w(yt, p, w)) for p in preds]
    for i, c in enumerate(C):
        rep[c]["rec"].append(np.mean([m[1][i] for m in cms])); rep[c]["prec"].append(np.mean([m[2][i] for m in cms])); rep[c]["f1"].append(np.mean([m[3][i] for m in cms]))
out["perclass_ci"] = {c: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in rep[c].items()} for c in C}
# lesions per class in test
out["test_lesions_per_class"] = {c: int(len(np.unique(lt[yt == i]))) for i, c in enumerate(C)}
# error audit (seed 42)
d = runs["proposed"][0]; p = d["test_tta"]; pred = p.argmax(1); conf = p.max(1)
wrong = np.where(pred != yt)[0]; top = wrong[np.argsort(-conf[wrong])][:30]
ids = meta.image_id.values[d["test_idx"]]
aud = pd.DataFrame(dict(image=ids[top], true=[C[i] for i in yt[top]], pred=[C[i] for i in pred[top]], conf=conf[top]))
aud.to_csv(A + "/t_top_errors.csv", index=False)
out["audit"] = dict(n_wrong=int(len(wrong)), min_conf=float(conf[top].min()), pairs=aud.groupby(["true", "pred"]).size().sort_values(ascending=False).reset_index().values.tolist(),
                    true_counts=aud.true.value_counts().to_dict())
# melanoma errors: where do missed melanomas go, confidence
m = yt == 4
out["mel_missed_conf_mean"] = float(np.mean([d["test_tta"][m & (d["test_tta"].argmax(1) != 4)].max(1).mean() for d in runs["proposed"]]))
out["mel_missed_pmel_mean"] = float(np.mean([d["test_tta"][m & (d["test_tta"].argmax(1) != 4), 4].mean() for d in runs["proposed"]]))
out["mel_detected_pmel_mean"] = float(np.mean([d["test_tta"][m & (d["test_tta"].argmax(1) == 4), 4].mean() for d in runs["proposed"]]))
# external per class recall
ext = pd.read_csv(O + "/external.csv"); ye = ext.label.values
ex = {}
for v in runs:
    cm = np.mean([conf_w(ye, r["ext_tta"].argmax(1)) for r in runs[v]], 0)
    ex[v] = {"recall": (np.diag(cm) / cm.sum(1)).tolist(), "precision": (np.diag(cm) / np.maximum(cm.sum(0), 1)).tolist()}
out["external_perclass"] = ex
out["external_counts"] = np.bincount(ye, minlength=7).tolist()
# training summary
out["train_summary"] = {v: [dict(seed=s, s1_val=r["cfg"]["s1_best_val_f1"], s2_val=r["cfg"]["s2_best_val_f1"], epochs2=len([h for h in r["cfg"]["history"] if h["stage"] == 2]),
                    best_epoch2=int(np.argmax([h["val_macro_f1"] for h in r["cfg"]["history"] if h["stage"] == 2]) + 1), minutes=r["cfg"]["train_minutes"]) for s, r in zip(SEEDS, runs[v])] for v in runs}
out["params_buffers"] = [runs["proposed"][0]["cfg"]["params"], runs["proposed"][0]["cfg"]["buffers"]]
# class share by partition
out["class_share"] = {s: (meta[meta.split == s].label.value_counts(normalize=True).sort_index() * 100).round(2).tolist() for s in ["train", "validation", "test"]}
json.dump(out, open(A + "/results2.json", "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ["perclass_ci", "audit", "mel_missed_conf_mean", "mel_missed_pmel_mean", "mel_detected_pmel_mean", "train_summary", "params_buffers", "class_share", "test_lesions_per_class"]}, indent=0, default=float)[:5000])
