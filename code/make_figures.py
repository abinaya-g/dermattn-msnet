import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from analyze import *

F = A + "/fig"
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .25, "font.family": "DejaVu Sans"})
res = json.load(open(A + "/results.json"))
runs = {v: [load(f"{v}__final_s{s}") for s in SEEDS] for v in ["proposed", "base_effnetv2b0"]}
d = runs["proposed"][0]
ti = d["test_idx"]
yt = Y[ti]
COL = plt.cm.tab10.colors

# ---- training curves (seed 42)
h = pd.DataFrame(d["cfg"]["history"])
h["g"] = np.arange(1, len(h) + 1)
nb = (h.stage == 1).sum()
for key, lab, fn in [(("train_acc", "val_acc"), "Accuracy", "curve_acc"), (("train_loss", "val_loss"), "Loss", "curve_loss")]:
    plt.figure(figsize=(7, 4.4))
    plt.plot(h.g, h[key[0]], label="Train")
    plt.plot(h.g, h[key[1]], label="Validation")
    plt.axvline(nb + .5, color="gray", ls="--", lw=1)
    plt.text(nb + .8, plt.ylim()[0] + .02 * (plt.ylim()[1] - plt.ylim()[0]), "Stage 2 (300 × 300)", fontsize=8, color="gray")
    plt.xlabel("Epoch")
    plt.ylabel(lab)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{F}/{fn}.png", dpi=200)
    plt.close()

# ---- confusion matrix (mean of three seeds, row-normalised)
cm = np.mean([conf_w(yt, r["test_tta"].argmax(1)) for r in runs["proposed"]], 0)
cmn = cm / cm.sum(1, keepdims=True)
plt.figure(figsize=(7, 6))
plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        plt.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > .5 else "black", fontsize=9)
plt.xticks(range(7), C)
plt.yticks(range(7), C)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.grid(False)
plt.colorbar(fraction=.046)
plt.tight_layout()
plt.savefig(f"{F}/confusion.png", dpi=200)
plt.close()

# ---- ROC / PR (seed 42)
p = d["test_tta"]
Yb = np.eye(7)[yt]
plt.figure(figsize=(6.6, 5.4))
for i, c in enumerate(C):
    fpr, tpr, _ = roc_curve(Yb[:, i], p[:, i])
    plt.plot(fpr, tpr, label=f"{c} (AUC={roc_auc_score(Yb[:, i], p[:, i]):.3f})", color=COL[i])
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(f"{F}/roc.png", dpi=200); plt.close()
plt.figure(figsize=(6.6, 5.4))
for i, c in enumerate(C):
    pr, rc, _ = precision_recall_curve(Yb[:, i], p[:, i])
    plt.plot(rc, pr, label=f"{c} (AP={average_precision_score(Yb[:, i], p[:, i]):.3f})", color=COL[i])
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(fontsize=8, loc="upper right")
plt.tight_layout(); plt.savefig(f"{F}/pr.png", dpi=200); plt.close()
per_class = pd.DataFrame({c: dict(auc=roc_auc_score(Yb[:, i], p[:, i]), ap=average_precision_score(Yb[:, i], p[:, i]), prev=Yb[:, i].mean()) for i, c in enumerate(C)}).T
per_class.to_csv(A + "/t_perclass_curves_seed42.csv")

# ---- class-wise reliability diagrams (pooled over seeds)
fig, ax = plt.subplots(2, 4, figsize=(13, 6.4))
P = np.concatenate([r["test_tta"] for r in runs["proposed"]])
YY = np.tile(yt, 3)
edges = np.linspace(0, 1, 11)


def rel(a, conf, corr, title):
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 10:
            xs.append(conf[m].mean()); ys.append(corr[m].mean()); ns.append(m.sum())
    a.plot([0, 1], [0, 1], "--", color="gray")
    a.plot(xs, ys, "o-", color=COL[0])
    a.set_title(title, fontsize=10); a.set_xlim(0, 1); a.set_ylim(0, 1)


rel(ax[0, 0], P.max(1), (P.argmax(1) == YY).astype(float), f"Overall (top-label), ECE = {res['calibration']['proposed']['overall_ece']:.3f}")
for i, c in enumerate(C):
    a = ax.flat[i + 1]
    rel(a, P[:, i], (YY == i).astype(float), f"{c}, ECE = {res['calibration']['proposed'][c]['ece_ovr']:.3f}")
for a in ax[1]:
    a.set_xlabel("Predicted probability")
for a in ax[:, 0]:
    a.set_ylabel("Observed frequency")
plt.tight_layout(); plt.savefig(f"{F}/calibration.png", dpi=200); plt.close()

# ---- t-SNE
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
emb = d["embedding"]
z = TSNE(2, random_state=42, perplexity=30, init="pca", learning_rate="auto").fit_transform(PCA(50, random_state=42).fit_transform(emb))
plt.figure(figsize=(7.5, 6))
for i, c in enumerate(C):
    m = yt == i
    plt.scatter(z[m, 0], z[m, 1], s=9, alpha=.65, label=c, color=COL[i])
plt.xlabel("t-SNE 1"); plt.ylabel("t-SNE 2"); plt.legend(fontsize=8, markerscale=1.5)
plt.tight_layout(); plt.savefig(f"{F}/tsne.png", dpi=200); plt.close()

# ---- Grad-CAM: all classes, correct and misclassified, with originals and lesion outline
sel = json.load(open(A + "/gradcam_sel.json"))
cams = d["cams"].astype(np.float32) / 255
from scipy.ndimage import zoom
fig, ax = plt.subplots(4, 7, figsize=(15.5, 9.2))
for j, c in enumerate(C):
    for k, kind in enumerate(["correct", "wrong"]):
        s = [x for x in sel if x["cls"] == c and x["kind"] == kind][0]
        im = np.asarray(Image.open(f"{A}/pick/pick/{s['image']}.jpg").convert("RGB").resize((300, 300), Image.BILINEAR))
        mk = np.asarray(Image.open(f"{A}/pick/pick/{s['image']}_segmentation.png").convert("L").resize((300, 300), Image.NEAREST)) > 127
        cam = zoom(cams[s["pos"]], 3.0, order=1)[:300, :300]
        a0, a1 = ax[2 * k, j], ax[2 * k + 1, j]
        a0.imshow(im); a1.imshow(im); a1.imshow(cam, cmap="jet", alpha=.45, vmin=0, vmax=1)
        a1.contour(mk, levels=[.5], colors="white", linewidths=1)
        a0.set_title(f"{c}" + ("" if k == 0 else ""), fontsize=10, fontweight="bold") if k == 0 else a0.set_title(f"true {c}", fontsize=9)
        a1.set_xlabel(f"pred {s['pred']} ({s['conf']:.2f})", fontsize=9)
        for a in (a0, a1):
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
ax[0, 0].set_ylabel("Correct: original", fontsize=9); ax[1, 0].set_ylabel("Correct: Grad-CAM", fontsize=9)
ax[2, 0].set_ylabel("Misclassified: original", fontsize=9); ax[3, 0].set_ylabel("Misclassified: Grad-CAM", fontsize=9)
plt.tight_layout(); plt.savefig(f"{F}/gradcam.png", dpi=170); plt.close()

# ---- accuracy / cost trade-off
lat = pd.read_csv(O + "/latency.csv").set_index("model")
lab = {"proposed": "DermAttn-MSNet", "base_effnetv2b0": "EfficientNetV2-B0", "base_cbam_effnetv2b0": "EffNetV2-B0 + CBAM", "base_resnet50": "ResNet50",
       "base_seresnet50": "SE-ResNet50", "base_densenet121": "DenseNet121", "base_mobilenetv3": "MobileNetV3-L", "base_deit_s": "DeiT-S", "base_swin_t": "Swin-T"}
plt.figure(figsize=(7.4, 5))
for v, n in lab.items():
    mu, sd = res["models"][v]["mu"]["mf1"], res["models"][v]["sd"]["mf1"] if "sd" in res["models"][v] else 0
    sd = res["models"][v]["sd"]["mf1"]
    plt.errorbar(lat.loc[v, "gmacs"], mu * 100, yerr=sd * 100, fmt="o", color="crimson" if v == "proposed" else "steelblue", capsize=3)
    plt.annotate(n, (lat.loc[v, "gmacs"], mu * 100), textcoords="offset points", xytext=(6, -12) if v == "base_deit_s" else (6, 4), fontsize=8)
plt.xscale("log"); plt.xlabel("Compute per image (GMACs, log scale)"); plt.ylabel("Test macro-F1 (%), mean ± SD of 3 seeds")
plt.tight_layout(); plt.savefig(f"{F}/tradeoff.png", dpi=200); plt.close()


# ---- schematic figures
def box(ax, x, y, w, h, text, fc="#dbeafe", ec="#1e3a8a", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else None, wrap=True)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color="#1e3a8a", lw=1.4))


fig, ax = plt.subplots(figsize=(12, 4.6)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
box(ax, .01, .5, .17, .4, "ImageNet weights\nEfficientNetV2-B0\n(backbone)", "#dbeafe", fs=10)
box(ax, .24, .45, .25, .5, "Stage 1: warm-up\n224 × 224 input\nbackbone frozen\nAdamW lr 1e-3, 10 epochs\ncosine schedule\nbatch size 32", "#fef3c7", "#b45309", 10)
box(ax, .55, .45, .25, .5, "Stage 2: fine-tuning\n300 × 300 input\nall layers trainable\nAdamW lr 1e-4 (backbone)\nand 3e-4 (new modules)\ncosine, ≤ 25 epochs, patience 7", "#fed7aa", "#c2410c", 9)
box(ax, .86, .5, .13, .4, "Final model\nbest validation\nmacro-F1 epoch", "#dcfce7", "#15803d", 10)
arrow(ax, .18, .7, .24, .7); arrow(ax, .49, .7, .55, .7); arrow(ax, .80, .7, .86, .7)
box(ax, .24, .03, .56, .28, "Weight transfer: Stage 2 continues the same network object. The Stage-1 weights with the highest validation\nmacro-F1 are restored, every parameter (backbone, multi-scale block, attention, head) is kept, and only the\ninput resolution and the set of trainable layers change.", "#f1f5f9", "#475569", 9)
arrow(ax, .52, .45, .52, .31)
plt.savefig(f"{F}/schedule.png", dpi=200, bbox_inches="tight"); plt.close()

fig, ax = plt.subplots(figsize=(12, 4.9)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
box(ax, .01, .38, .12, .24, "Test image\n300 × 300\nlesion-disjoint", fs=9)
for i, t in enumerate(["original", "horizontal flip", "vertical flip", "both flips"]):
    y = .78 - i * .22
    box(ax, .21, y, .14, .13, t, "#dbeafe", fs=9); box(ax, .40, y, .11, .13, "model → p_t", "#fed7aa", "#c2410c", 9)
    arrow(ax, .13, .5, .21, y + .065); arrow(ax, .35, y + .065, .40, y + .065); arrow(ax, .51, y + .065, .575, .5)
box(ax, .575, .38, .12, .24, "mean of 4\nsoftmax\nvectors p_TTA", "#dbeafe", fs=9)
box(ax, .78, .75, .2, .2, "Metrics\nacc, BAcc, F1, MCC, κ\nROC / PR AUC", "#dcfce7", "#15803d", 8)
box(ax, .78, .48, .2, .2, "Uncertainty\nlesion-level bootstrap CI\n3 seeds; ECE (overall, per class)", "#dcfce7", "#15803d", 8)
box(ax, .78, .21, .2, .2, "Explainability\nGrad-CAM (all classes, errors)\nlesion-mask scoring, t-SNE", "#dcfce7", "#15803d", 8)
for y in (.85, .58, .31):
    arrow(ax, .695, .5, .78, y)
plt.savefig(f"{F}/tta_pipeline.png", dpi=200, bbox_inches="tight"); plt.close()

fig, ax = plt.subplots(figsize=(12.5, 6.2)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
steps = [("1", "HAM10000 corpus: 10,015 images, 7,470 lesions, 7 classes", "#dbeafe"),
         ("2", "Lesion-level split 60/20/20 (GroupShuffleSplit); zero lesion overlap; near-duplicate audit", "#e5e7eb"),
         ("3", "GPU input pipeline: resize, flips, rotation, zoom, contrast, brightness; imbalance handling", "#fed7aa"),
         ("4", "Stage 1 (224 px, frozen backbone, 10 epochs)", "#dbeafe"),
         ("5", "Stage 2 (300 px, full fine-tuning, ≤ 25 epochs); best validation macro-F1 epoch kept", "#fef3c7"),
         ("6", "Loss strategy chosen on validation macro-F1 (3 seeds); same recipe for all baselines", "#fed7aa"),
         ("7", "Test: four-view flip TTA; ablations and 8 baselines under the same protocol", "#dbeafe"),
         ("8", "Lesion-level bootstrap, 3 seeds, class-wise calibration, 5-fold check, BCN20000 external test", "#dcfce7"),
         ("9", "Grad-CAM for all classes, lesion-mask scoring, melanoma error analysis, latency", "#dcfce7")]
for i, (n, t, c) in enumerate(steps):
    y = .9 - i * .105
    box(ax, .04, y - .035, .92, .08, f"{n}.  {t}", c, fs=10)
    if i < len(steps) - 1:
        arrow(ax, .5, y - .035, .5, y - .07)
plt.savefig(f"{F}/workflow.png", dpi=200, bbox_inches="tight"); plt.close()
print("figs ok", os.listdir(F))
