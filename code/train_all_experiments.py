"""DermAttn-MSNet: lesion-disjoint HAM10000 experiments (training, comparisons,
ablations, external evaluation on BCN20000, duplicate audit, Grad-CAM, latency).

Usage (Kaggle GPU kernel): python script.py            # orchestrates everything
                           python script.py run <json> # one training run
"""
import os, sys, json, time, glob, hashlib, subprocess, threading, queue, random, traceback, inspect
import numpy as np
import pandas as pd

OUT = "/kaggle/working/out"
CACHE = "/kaggle/temp"
T0 = time.time()
TIME_LIMIT = 11.0 * 3600
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SEEDS = [42, 1, 2]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SPLIT_MD5 = {"train": "4cca8ce3e799ae0ea37a896d9aefd4e3",
             "validation": "9371159038fa585fad3f4376d514faef",
             "test": "116802589d9a75ff48b58338350bbad0"}
# hyper-parameters (fixed before any test-set evaluation)
BS = 32
S1_EPOCHS, S1_LR = 10, 1e-3
S2_EPOCHS, S2_LR_BACKBONE, S2_LR_NEW, S2_PATIENCE = 25, 1e-4, 3e-4, 7
WD = 1e-4

BASELINES = {
    "base_effnetv2b0": "tf_efficientnetv2_b0.in1k",
    "base_resnet50": "resnet50.a1_in1k",
    "base_densenet121": "densenet121.ra_in1k",
    "base_mobilenetv3": "mobilenetv3_large_100.ra_in1k",
    "base_seresnet50": "seresnet50.ra2_in1k",
    "base_cbam_effnetv2b0": "tf_efficientnetv2_b0.in1k",
    "base_deit_s": "deit_small_patch16_224.fb_in1k",
    "base_swin_t": "swin_tiny_patch4_window7_224.ms_in1k",
}
ABLATIONS = ["abl_no_ms", "abl_no_ca", "abl_no_sa", "abl_no_attn", "abl_gap_only", "abl_cbam_ca"]
LOSSES = ["ce", "invfreq", "sqrtinv", "focal", "cb", "oversample"]


# ---------------------------------------------------------------- data cache
def find(name):
    hits = glob.glob("/kaggle/input/**/" + name, recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return sorted(hits)[0]


def load_one(path):
    from PIL import Image
    im = Image.open(path)
    im.draft("RGB", (600, 600))
    return np.asarray(im.convert("RGB").resize((300, 300), Image.BILINEAR), dtype=np.uint8)


def load_mask(path):
    from PIL import Image
    return (np.asarray(Image.open(path).convert("L").resize((300, 300), Image.NEAREST)) > 127).astype(np.uint8)


def cache_array(paths, fname, fn=load_one, shape=(300, 300, 3)):
    from multiprocessing import Pool
    arr = np.lib.format.open_memmap(fname, mode="w+", dtype=np.uint8, shape=(len(paths),) + shape)
    with Pool(4) as p:
        for i, a in enumerate(p.imap(fn, paths, chunksize=16)):
            arr[i] = a
    arr.flush()


def make_split(meta):
    from sklearn.model_selection import GroupShuffleSplit
    g1 = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=42)
    tr, tmp = next(g1.split(meta, groups=meta["lesion_id"]))
    tmpdf = meta.iloc[tmp]
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    va, te = next(g2.split(tmpdf, groups=tmpdf["lesion_id"]))
    split = np.empty(len(meta), dtype=object)
    split[tr] = "train"
    split[tmp[va]] = "validation"
    split[tmp[te]] = "test"
    return split


def prepare():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    meta = pd.read_csv(find("HAM10000_metadata.csv"))
    files = {os.path.splitext(os.path.basename(p))[0]: p
             for p in glob.glob("/kaggle/input/**/ISIC_*.jpg", recursive=True)
             if "ham10000_images" in p.lower()}
    meta["path"] = meta.image_id.map(files)
    assert meta.path.notna().all() and len(meta) == 10015
    meta["label"] = meta.dx.map({c: i for i, c in enumerate(CLASSES)})
    meta["split"] = make_split(meta)
    for s, h in SPLIT_MD5.items():
        got = hashlib.md5("".join(sorted(meta[meta.split == s].image_id)).encode()).hexdigest()
        assert got == h, f"split {s} differs from the original partition"
    # stratified, lesion-grouped 5-fold assignment (partition-sensitivity study)
    from sklearn.model_selection import StratifiedGroupKFold
    meta["fold"] = -1
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for k, (_, te) in enumerate(skf.split(meta, meta.label, meta.lesion_id)):
        meta.loc[meta.index[te], "fold"] = k
    meta.drop(columns="path").to_csv(f"{OUT}/ham_split.csv", index=False)
    meta.to_csv(f"{CACHE}/meta.csv", index=False)
    cache_array(list(meta.path), f"{CACHE}/ham.npy")
    masks = {os.path.basename(p).replace("_segmentation.png", ""): p
             for p in glob.glob("/kaggle/input/**/*_segmentation.png", recursive=True)}
    if all(i in masks for i in meta.image_id):
        cache_array([masks[i] for i in meta.image_id], f"{CACHE}/masks.npy", load_mask, (300, 300))
    # external set: BCN20000 images inside the ISIC 2019 training release
    try:
        gt = pd.read_csv(find("ISIC_2019_Training_GroundTruth.csv"))
        md = pd.read_csv(find("ISIC_2019_Training_Metadata.csv"))
        df = gt.merge(md[["image", "lesion_id"]], on="image")
        n_all = len(df)
        df = df[df.lesion_id.fillna("").str.startswith("BCN_")]
        n_bcn = len(df)
        ham_ids = set(meta.image_id)
        df = df[~df.image.str.replace("_downsampled", "").isin(ham_ids)]
        n_nooverlap = len(df)
        lab = {"AK": "akiec", "BCC": "bcc", "BKL": "bkl", "DF": "df", "MEL": "mel", "NV": "nv", "VASC": "vasc"}
        col = df[list(lab) + ["SCC"]].values.argmax(1)
        names = (list(lab) + ["SCC"])
        df["isic"] = [names[i] for i in col]
        df = df[df.isic != "SCC"].copy()
        df["label"] = df.isic.map(lambda x: CLASSES.index(lab[x]))
        p = {os.path.splitext(os.path.basename(x))[0]: x
             for x in glob.glob("/kaggle/input/**/ISIC_*.jpg", recursive=True) if "isic_2019" in x.lower()}
        df["path"] = df.image.map(p)
        df = df[df.path.notna()].reset_index(drop=True)
        json.dump({"isic2019_total": n_all, "bcn": n_bcn, "bcn_without_ham_ids": n_nooverlap,
                   "used": len(df), "lesions": int(df.lesion_id.nunique()),
                   "per_class": {CLASSES[k]: int(v) for k, v in df.label.value_counts().items()}},
                  open(f"{OUT}/external_info.json", "w"))
        df[["image", "lesion_id", "label"]].to_csv(f"{OUT}/external.csv", index=False)
        cache_array(list(df.path), f"{CACHE}/ext.npy")
        print("external cached", len(df), flush=True)
    except Exception:
        traceback.print_exc()
    print("cache ready", time.time() - T0, flush=True)


# ---------------------------------------------------------------- audit
def dhash_bits(a):
    """64-bit DCT perceptual hash."""
    from PIL import Image
    from scipy.fft import dctn
    g = np.asarray(Image.fromarray(a).convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32)
    d = dctn(g, norm="ortho")[:8, :8].ravel()
    return d > np.median(d[1:])


def duplicate_audit():
    import torch, timm
    meta = pd.read_csv(f"{CACHE}/meta.csv")
    ham = np.load(f"{CACHE}/ham.npy", mmap_mode="r")
    md5 = [hashlib.md5(ham[i].tobytes()).hexdigest() for i in range(len(ham))]
    H = np.stack([dhash_bits(np.asarray(ham[i])) for i in range(len(ham))]).astype(np.float32)
    m = timm.create_model("tf_efficientnetv2_b0.in1k", pretrained=True, num_classes=0).cuda().eval()
    mean = torch.tensor(MEAN).view(1, 3, 1, 1).cuda()
    std = torch.tensor(STD).view(1, 3, 1, 1).cuda()
    E = []
    with torch.no_grad():
        for i in range(0, len(ham), 128):
            x = torch.from_numpy(np.array(ham[i:i + 128])).cuda().permute(0, 3, 1, 2).float() / 255
            E.append(torch.nn.functional.normalize(m((x - mean) / std), dim=1))
    E = torch.cat(E)
    H = torch.from_numpy(H).cuda()
    idx = {s: np.where(meta.split == s)[0] for s in SPLIT_MD5}
    res = {"exact_duplicates_across_partitions": 0}
    for s1, s2 in [("test", "train"), ("validation", "train"), ("test", "validation")]:
        a, b = idx[s1], idx[s2]
        res["exact_duplicates_across_partitions"] += len(set(md5[i] for i in a) & set(md5[i] for i in b))
        ham_d = torch.cdist(H[a], H[b], p=1)
        cos = E[a] @ E[b].T
        hmin, harg = ham_d.min(1)
        cmax, carg = cos.max(1)
        tab = pd.DataFrame({"image": meta.image_id.values[a], "label": meta.label.values[a],
                            "nn_cos": cmax.cpu().numpy(),
                            "nn_cos_image": meta.image_id.values[b[carg.cpu().numpy()]],
                            "nn_cos_label": meta.label.values[b[carg.cpu().numpy()]],
                            "nn_ham": hmin.cpu().numpy(),
                            "nn_ham_image": meta.image_id.values[b[harg.cpu().numpy()]],
                            "cos_at_ham": cos[torch.arange(len(a)), harg].cpu().numpy()})
        tab.to_csv(f"{OUT}/dup_{s1}_{s2}.csv", index=False)
        res[f"{s1}_{s2}"] = {
            "cos>=0.99": int((tab.nn_cos >= 0.99).sum()), "cos>=0.97": int((tab.nn_cos >= 0.97).sum()),
            "cos>=0.95": int((tab.nn_cos >= 0.95).sum()), "ham<=4": int((tab.nn_ham <= 4).sum()),
            "ham<=8": int((tab.nn_ham <= 8).sum()),
            "ham<=8_and_cos>=0.95": int(((tab.nn_ham <= 8) & (tab.cos_at_ham >= 0.95)).sum())}
        if (s1, s2) == ("test", "train"):
            from PIL import Image, ImageDraw
            top = tab.sort_values("nn_cos", ascending=False).head(12)
            pos = {v: i for i, v in enumerate(meta.image_id)}
            sheet = Image.new("RGB", (4 * 600, 3 * 320), "white")
            for n, r in enumerate(top.itertuples()):
                x, y = (n % 4) * 600, (n // 4) * 320
                sheet.paste(Image.fromarray(np.array(ham[pos[r.image]])), (x, y + 20))
                sheet.paste(Image.fromarray(np.array(ham[pos[r.nn_cos_image]])), (x + 300, y + 20))
                ImageDraw.Draw(sheet).text((x + 5, y + 5), f"{r.image} | {r.nn_cos_image} cos={r.nn_cos:.3f}", fill="black")
            sheet.save(f"{OUT}/dup_top_pairs.png")
    json.dump(res, open(f"{OUT}/dup_summary.json", "w"), indent=1)
    print("audit", res, flush=True)


# ---------------------------------------------------------------- models
def build_model(variant, pretrained=True):
    import torch, timm
    import torch.nn as nn
    import torch.nn.functional as F

    class ChannelAtt(nn.Module):
        def __init__(self, c=128, r=8, conventional=False):
            super().__init__()
            self.conventional = conventional
            self.fc1 = nn.Conv2d(c, c // r, 1)
            self.fc2 = nn.Conv2d(c // r, c, 1)

        def forward(self, x):
            a = self.fc2(F.silu(self.fc1(x.mean((2, 3), keepdim=True))))
            m = self.fc2(F.silu(self.fc1(x.amax((2, 3), keepdim=True))))
            g = torch.sigmoid(a + m) if self.conventional else torch.sigmoid(a) + torch.sigmoid(m)
            return x * g

    class SpatialAtt(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(2, 1, 7, padding=3)

        def forward(self, x):
            z = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
            return x * torch.sigmoid(self.conv(z))

    class MultiScale(nn.Module):
        def __init__(self, cin, c=128):
            super().__init__()
            self.b1 = nn.Conv2d(cin, c, 1)
            self.b2 = nn.Conv2d(cin, c, 3, padding=1)
            self.b3 = nn.Conv2d(cin, c, 3, padding=2, dilation=2)
            self.bn = nn.BatchNorm2d(3 * c)
            self.fuse = nn.Conv2d(3 * c, c, 1)

        def forward(self, x):
            z = torch.cat([F.silu(self.b1(x)), F.silu(self.b2(x)), F.silu(self.b3(x))], 1)
            return F.silu(self.fuse(self.bn(z)))

    class DermAttn(nn.Module):
        def __init__(self, v):
            super().__init__()
            self.backbone = timm.create_model("tf_efficientnetv2_b0.in1k", pretrained=pretrained,
                                              num_classes=0, global_pool="")
            cin = 1280
            if v == "abl_no_ms":
                self.ms = nn.Sequential(nn.Conv2d(cin, 128, 1), nn.BatchNorm2d(128), nn.SiLU())
            else:
                self.ms = MultiScale(cin)
            use_ca = v not in ("abl_no_ca", "abl_no_attn")
            use_sa = v not in ("abl_no_sa", "abl_no_attn")
            self.ca = ChannelAtt(conventional=(v == "abl_cbam_ca")) if use_ca else nn.Identity()
            self.sa = SpatialAtt() if use_sa else nn.Identity()
            self.gap_only = v == "abl_gap_only"
            d = 128 if self.gap_only else 256
            self.bn = nn.BatchNorm1d(d)
            self.drop1 = nn.Dropout(0.35)
            self.fc = nn.Linear(d, 256)
            self.drop2 = nn.Dropout(0.25)
            self.out = nn.Linear(256, 7)

        def features(self, x):
            return self.sa(self.ca(self.ms(self.backbone(x))))

        def head(self, f):
            z = f.mean((2, 3))
            if not self.gap_only:
                z = torch.cat([z, f.amax((2, 3))], 1)
            self.embedding = F.silu(self.fc(self.drop1(self.bn(z))))
            return self.out(self.drop2(self.embedding))

        def forward(self, x):
            return self.head(self.features(x))

        def new_modules(self):
            return [m for n, m in self.named_children() if n != "backbone"]

    class CBAMBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model("tf_efficientnetv2_b0.in1k", pretrained=pretrained,
                                              num_classes=0, global_pool="")
            self.ca = ChannelAtt(1280, 16, conventional=True)
            self.sa = SpatialAtt()
            self.out = nn.Linear(1280, 7)

        def features(self, x):
            return self.sa(self.ca(self.backbone(x)))

        def head(self, f):
            return self.out(f.mean((2, 3)))

        def forward(self, x):
            return self.head(self.features(x))

        def new_modules(self):
            return [self.ca, self.sa, self.out]

    if variant == "proposed" or variant.startswith("abl_"):
        return DermAttn(variant)
    if variant == "base_cbam_effnetv2b0":
        return CBAMBase()
    m = timm.create_model(BASELINES[variant], pretrained=pretrained, num_classes=7)
    m.new_modules = lambda: [m.get_classifier()]
    return m


# ---------------------------------------------------------------- training
def augment(x):
    """x: float tensor in [0,255], NCHW, on GPU."""
    import torch, torch.nn.functional as F, math
    n, dev = x.shape[0], x.device
    u = lambda a: (torch.rand(n, device=dev) * 2 - 1) * a
    ang = u(0.08 * 2 * math.pi)
    sc = 1 + u(0.10)
    fx = (torch.rand(n, device=dev) < 0.5).float() * -2 + 1
    fy = (torch.rand(n, device=dev) < 0.5).float() * -2 + 1
    T = torch.zeros(n, 2, 3, device=dev)
    T[:, 0, 0] = torch.cos(ang) * sc * fx
    T[:, 0, 1] = -torch.sin(ang) * sc * fy
    T[:, 1, 0] = torch.sin(ang) * sc * fx
    T[:, 1, 1] = torch.cos(ang) * sc * fy
    g = F.affine_grid(T, x.shape, align_corners=False)
    x = F.grid_sample(x, g, padding_mode="reflection", align_corners=False)
    c = (1 + u(0.12)).view(n, 1, 1, 1)
    mu = x.mean((2, 3), keepdim=True)
    x = (x - mu) * c + mu + (u(0.08) * 255).view(n, 1, 1, 1)
    return x.clamp(0, 255)


def prep(batch_np, size, train):
    import torch, torch.nn.functional as F
    x = torch.from_numpy(batch_np).cuda(non_blocking=True).permute(0, 3, 1, 2).float()
    if size != 300:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    if train:
        x = augment(x)
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x / 255 - mean) / std


def predict(model, arr, idx, size, bs=64):
    """returns (probs without TTA, probs with four-view flip TTA)"""
    import torch
    model.eval()
    plain, tta = [], []
    with torch.no_grad(), torch.autocast("cuda"):
        for i in range(0, len(idx), bs):
            x = prep(np.array(arr[idx[i:i + bs]]), size, False)
            ps = [model(v).float().softmax(1) for v in (x, x.flip(3), x.flip(2), x.flip((2, 3)))]
            plain.append(ps[0].cpu())
            tta.append((sum(ps) / 4).cpu())
    return torch.cat(plain).numpy(), torch.cat(tta).numpy()


def train_run(cfg):
    import torch, torch.nn.functional as F
    from sklearn.metrics import f1_score, accuracy_score
    seed, variant, loss_name = cfg["seed"], cfg["variant"], cfg["loss"]
    fold = cfg.get("fold")
    name = cfg["name"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    meta = pd.read_csv(f"{CACHE}/meta.csv")
    ham = np.load(f"{CACHE}/ham.npy", mmap_mode="r")
    y = meta.label.values
    if fold is None:
        tr, va, te = (np.where(meta.split == s)[0] for s in ["train", "validation", "test"])
    else:
        te = np.where(meta.fold == fold)[0]
        va = np.where(meta.fold == (fold + 1) % 5)[0]
        tr = np.where((meta.fold != fold) & (meta.fold != (fold + 1) % 5))[0]
    assert not set(meta.lesion_id.values[tr]) & set(meta.lesion_id.values[te])
    nk = np.bincount(y[tr], minlength=7).astype(np.float64)
    N = nk.sum()
    w = None
    if loss_name == "invfreq":
        w = N / (7 * nk)
    elif loss_name == "sqrtinv":
        w = np.sqrt(N / (7 * nk))
    elif loss_name == "cb":
        w = (1 - 0.999) / (1 - 0.999 ** nk)
    if w is not None:
        w = w * N / (w * nk).sum()          # mean weight over training images = 1
        w = torch.tensor(w, dtype=torch.float32).cuda()

    def loss_fn(logits, t):
        ce = F.cross_entropy(logits.float(), t, reduction="none")
        if loss_name == "focal":
            return (((1 - torch.exp(-ce)) ** 2) * ce).mean()
        if w is not None:
            return (ce * w[t]).mean()
        return ce.mean()

    model = build_model(variant).cuda()
    native224 = variant in ("base_deit_s", "base_swin_t")
    s1_size, s2_size = 224, (224 if native224 else 300)
    new_params = [p for m in model.new_modules() for p in m.parameters()]
    new_ids = {id(p) for p in new_params}
    back_params = [p for p in model.parameters() if id(p) not in new_ids]
    hist = []
    rng = np.random.default_rng(seed)

    def epoch_indices():
        if loss_name == "oversample":
            p = (1.0 / nk)[y[tr]]
            return rng.choice(tr, size=len(tr), replace=True, p=p / p.sum())
        return rng.permutation(tr)

    def run_stage(stage, size, epochs, groups, patience):
        opt = torch.optim.AdamW(groups, weight_decay=WD)
        steps = len(tr) // BS
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda")
        best, best_state, bad = -1, None, 0
        for ep in range(1, epochs + 1):
            model.train()
            if stage == 1:                      # frozen backbone, BN statistics fixed
                model.eval()
                for m in model.new_modules():
                    m.train()
            order = epoch_indices()
            tot, cor, ls = 0, 0, 0.0
            for s in range(steps):
                ib = np.sort(order[s * BS:(s + 1) * BS])
                x = prep(np.array(ham[ib]), size, True)
                t = torch.from_numpy(y[ib]).cuda().long()
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda"):
                    logits = model(x)
                loss = loss_fn(logits, t)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sch.step()
                tot += len(ib)
                cor += int((logits.argmax(1) == t).sum())
                ls += float(loss.detach()) * len(ib)
            model.eval()
            pv = []
            with torch.no_grad(), torch.autocast("cuda"):
                for i in range(0, len(va), 64):
                    pv.append(model(prep(np.array(ham[va[i:i + 64]]), size, False)).float().cpu())
            pv = torch.cat(pv)
            vl = float(loss_fn(pv.cuda(), torch.from_numpy(y[va]).cuda().long()))
            pred = pv.argmax(1).numpy()
            f1 = f1_score(y[va], pred, average="macro")
            hist.append(dict(stage=stage, epoch=ep, train_acc=cor / tot, train_loss=ls / tot,
                             val_acc=accuracy_score(y[va], pred), val_loss=vl, val_macro_f1=f1,
                             lr=opt.param_groups[-1]["lr"]))
            print(name, stage, ep, f"trn {cor/tot:.3f} val {hist[-1]['val_acc']:.3f} f1 {f1:.4f}", flush=True)
            if f1 > best:
                best, bad = f1, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if patience and bad >= patience:
                    break
        model.load_state_dict(best_state)       # best validation macro-F1 carries forward
        return best

    t = time.time()
    for p in back_params:
        p.requires_grad = False
    s1 = run_stage(1, s1_size, S1_EPOCHS, [{"params": new_params, "lr": S1_LR}], None)
    out = {"test_s1": predict(model, ham, te, s1_size)[1]}
    for p in back_params:
        p.requires_grad = True
    s2 = run_stage(2, s2_size, S2_EPOCHS,
                   [{"params": back_params, "lr": S2_LR_BACKBONE}, {"params": new_params, "lr": S2_LR_NEW}],
                   S2_PATIENCE)
    train_minutes = (time.time() - t) / 60
    out["val"], out["val_tta"] = predict(model, ham, va, s2_size)
    out["test"], out["test_tta"] = predict(model, ham, te, s2_size)
    out["val_idx"], out["test_idx"] = va, te
    if fold is None and cfg.get("external") and os.path.exists(f"{CACHE}/ext.npy"):
        ext = np.load(f"{CACHE}/ext.npy", mmap_mode="r")
        out["ext"], out["ext_tta"] = predict(model, ext, np.arange(len(ext)), s2_size)
    if variant == "proposed" and seed == 42 and fold is None and loss_name == cfg.get("final_loss"):
        torch.save(model.state_dict(), f"{OUT}/dermattn_msnet_seed42.pt")
        model.eval()
        emb = []
        with torch.no_grad():
            for i in range(0, len(te), 64):
                model(prep(np.array(ham[te[i:i + 64]]), s2_size, False))
                emb.append(model.embedding.cpu())
        out["embedding"] = torch.cat(emb).numpy()
    if cfg.get("gradcam") and os.path.exists(f"{CACHE}/masks.npy"):
        gradcam(model, ham, meta, te, s2_size, name, out)
    np.savez_compressed(f"{OUT}/{name}.npz", **out)
    json.dump(dict(cfg, s1_best_val_f1=s1, s2_best_val_f1=s2, train_minutes=train_minutes,
                   stage1_size=s1_size, stage2_size=s2_size,
                   params=sum(p.numel() for p in model.parameters()),
                   buffers=sum(b.numel() for b in model.buffers() if b.dtype.is_floating_point),
                   history=hist), open(f"{OUT}/{name}.json", "w"))
    print(name, "done", f"{train_minutes:.1f} min", flush=True)


def gradcam(model, ham, meta, te, size, name, out):
    """Grad-CAM on the final feature map for every test image; scored against lesion masks."""
    import torch, torch.nn.functional as F
    masks = np.load(f"{CACHE}/masks.npy", mmap_mode="r")
    model.eval()
    cams, inside, hit, frac, preds = [], [], [], [], []
    for i in range(0, len(te), 32):
        ib = te[i:i + 32]
        x = prep(np.array(ham[ib]), size, False)
        f = model.features(x) if hasattr(model, "features") else model.forward_features(x)
        logits = model.head(f) if hasattr(model, "features") else model.forward_head(f)
        pred = logits.argmax(1)
        g, = torch.autograd.grad(logits[torch.arange(len(ib)), pred].sum(), f)
        cam = F.relu((g.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True))
        cam = F.interpolate(cam.float(), size=(300, 300), mode="bilinear", align_corners=False)[:, 0].detach()
        cam = cam / (cam.amax((1, 2), keepdim=True) + 1e-8)
        m = torch.from_numpy(np.array(masks[ib])).cuda().float()
        tot = cam.sum((1, 2))
        inside += ((cam * m).sum((1, 2)) / (tot + 1e-8)).cpu().tolist()
        flat = cam.flatten(1).argmax(1)
        h = m.flatten(1)[torch.arange(len(ib)), flat]
        h[tot <= 0] = 0
        hit += h.cpu().tolist()
        frac += m.mean((1, 2)).cpu().tolist()
        preds += pred.cpu().tolist()
        cams.append((cam[:, ::3, ::3] * 255).byte().cpu().numpy())
    out["cam_inside"], out["cam_point"], out["mask_frac"] = np.array(inside), np.array(hit), np.array(frac)
    out["cam_pred"] = np.array(preds)
    if name.endswith("_s42"):
        out["cams"] = np.concatenate(cams)


# ---------------------------------------------------------------- latency
def latency(final_loss):
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    res = []
    for v in ["proposed"] + list(BASELINES):
        size = 224 if v in ("base_deit_s", "base_swin_t") else 300
        m = build_model(v, pretrained=False).cuda().eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m(torch.zeros(1, 3, size, size).cuda())
        row = {"model": v, "size": size, "params": sum(p.numel() for p in m.parameters()),
               "gmacs": fc.get_total_flops() / 2e9}
        for bs in (1, 32):
            x = torch.randn(bs, 3, size, size).cuda()
            for tta in (False, True):
                views = [x, x.flip(3), x.flip(2), x.flip((2, 3))] if tta else [x]
                with torch.no_grad():
                    for _ in range(10):
                        for q in views:
                            m(q)
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    for _ in range(50):
                        for q in views:
                            m(q).softmax(1)
                    torch.cuda.synchronize()
                row[f"gpu_ms_bs{bs}_tta{int(tta)}"] = (time.perf_counter() - t) / 50 / bs * 1000
        m = m.cpu()
        torch.set_num_threads(4)
        x = torch.randn(1, 3, size, size)
        for tta in (False, True):
            with torch.no_grad():
                for _ in range(3):
                    m(x)
                t = time.perf_counter()
                for _ in range(20):
                    for _ in range(4 if tta else 1):
                        m(x)
            row[f"cpu_ms_tta{int(tta)}"] = (time.perf_counter() - t) / 20 * 1000
        res.append(row)
        print(row, flush=True)
    pd.DataFrame(res).to_csv(f"{OUT}/latency.csv", index=False)
    json.dump({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__},
              open(f"{OUT}/latency_env.json", "w"))


# ---------------------------------------------------------------- orchestration
def run_queue(cfgs, ngpu):
    q = queue.Queue()
    for c in cfgs:
        q.put(c)
    lock = threading.Lock()

    def worker(g):
        while True:
            try:
                c = q.get_nowait()
            except queue.Empty:
                return
            if time.time() - T0 > TIME_LIMIT - 1500:
                print("time budget: skipping", c["name"], flush=True)
                continue
            if os.path.exists(f"{OUT}/{c['name']}.json"):
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            for attempt in (1, 2):
                with open(f"{OUT}/{c['name']}.log", "w") as log:
                    r = subprocess.run([sys.executable, os.path.abspath(__file__), "run", json.dumps(c)],
                                       env=env, stdout=log, stderr=subprocess.STDOUT)
                if r.returncode == 0:
                    break
            with lock:
                tail = open(f"{OUT}/{c['name']}.log").read().splitlines()[-4:]
                print(f"[{(time.time()-T0)/60:.0f} min] {c['name']} rc={r.returncode}", *tail, sep="\n", flush=True)

    ts = [threading.Thread(target=worker, args=(g,)) for g in range(ngpu)]
    [t.start() for t in ts]
    [t.join() for t in ts]


def main():
    import torch, timm, sklearn
    ngpu = torch.cuda.device_count()
    print("GPUs", ngpu, [torch.cuda.get_device_name(i) for i in range(ngpu)], flush=True)
    prepare()
    json.dump({"python": sys.version, "torch": torch.__version__, "timm": timm.__version__,
               "sklearn": sklearn.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
               "gpus": [torch.cuda.get_device_name(i) for i in range(ngpu)]},
              open(f"{OUT}/environment.json", "w"), indent=1)
    subprocess.run(f"pip freeze > {OUT}/pip_freeze.txt", shell=True)
    for v in set(BASELINES.values()):        # download weights once
        timm.create_model(v, pretrained=True)
    duplicate_audit()
    torch.cuda.empty_cache()

    # phase 1: imbalance strategies for the proposed model (selection on validation only)
    run_queue([{"name": f"proposed__{l}_s{s}", "variant": "proposed", "loss": l, "seed": s}
               for s in SEEDS for l in LOSSES], ngpu)
    score = {}
    for l in LOSSES:
        v = [json.load(open(p))["s2_best_val_f1"] for p in glob.glob(f"{OUT}/proposed__{l}_s*.json")]
        if v:
            score[l] = float(np.mean(v))
    best = max(score, key=score.get)
    json.dump({"val_macro_f1": score, "selected": best}, open(f"{OUT}/loss_selection.json", "w"))
    print("selected loss", best, score, flush=True)

    # phase 2: proposed (with external evaluation and Grad-CAM), baselines, ablations
    cfgs = []
    for s in SEEDS:
        for v in ["proposed"] + list(BASELINES) + ABLATIONS:
            c = {"name": f"{v}__final_s{s}", "variant": v, "loss": best, "seed": s, "final_loss": best}
            if v == "proposed" or v.startswith("base_"):
                c["external"] = True
            if v in ("proposed", "base_effnetv2b0"):
                c["gradcam"] = True
            cfgs.append(c)
    run_queue(cfgs, ngpu)

    # phase 3: stratified lesion-grouped 5-fold check
    run_queue([{"name": f"{v}__fold{k}_s42", "variant": v, "loss": best, "seed": 42, "fold": k}
               for k in range(5) for v in ["proposed", "base_effnetv2b0"]], ngpu)
    try:
        latency(best)
    except Exception:
        traceback.print_exc()
    print("ALL DONE", (time.time() - T0) / 3600, "h", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "run":
        train_run(json.loads(sys.argv[2]))
    else:
        main()
