"""Real-data experiments (exploratory). Settings are fixed in advance and every result is reported.

Data: own photos (set 1: 69, set 2: 59, 21 pieces, rated 1-5) and Open Images set 3 (71 rated crops).
Tests:
  A  train on sets 1+2 (own)  -> test set 3 (other people's photos; never used for training)
  B  train on set 1           -> test set 2 (held-out own pieces)
  C  leave-one-piece-out over sets 1+2 (pair accuracy and best-of-N, the app's ranking use)

Part 1 (this file, features): heads on frozen features
  1  logistic head, average-pooled layer4 features (the Section 11 setup)
  2  logistic head, average + max-pooled features (max keeps local hotspots)
  3  logistic head, deep features + 8 hand features (bright share, brightness, contrast, hotspot stats, saturation)
  4  pairwise ranking head (logistic on within-piece feature differences), for ordering shots of one piece
  5  ensemble: mean of standardised head scores over the networks
Part 2 (real_finetune_layer4.py): unfreeze layer4 and fine-tune on real photos.
"""
import json, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
GLARE_WORK = os.environ.get("GLARE_WORK", os.path.expanduser("~/glare_work"))  # working folder for data, crops and weights
OUT = os.path.join(HERE, "..", "results")
MODEL_DIR = os.path.join(GLARE_WORK, "Deep_Learning_Final_Glare")
OI_DIR = os.path.join(GLARE_WORK, "openimages/upload/openimages")
OWN_CROPS = os.path.join(GLARE_WORK, "own_crops_art")
CACHE = os.path.join(GLARE_WORK, "feature_cache"); os.makedirs(CACHE, exist_ok=True)
torch.set_num_threads(4)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEED = 42

own = pd.read_csv(f"{OUT}/real_scores_own.csv")
oi = pd.read_csv(f"{OUT}/real_scores_openimages.csv")
own_p = [f"{OWN_CROPS}/{f}.jpg" for f in own["file"]]
oi_p = [f"{OI_DIR}/art/{i}.jpg" for i in oi["image_id"]]
NETS = ["imagenet", "late_layers_lr1e-4", "late_layers_lr1e-4_10ep", "late_layers_lr1e-4_mix", "late_layers_lr1e-4_bs16",
        "late_layers_lr1e-4_bs64", "unfrozen_lr1e-4", "late_layers_v2", "late_layers_seed7"]
tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                          transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def make(name):
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2); m.fc = nn.Linear(2048, 2)
    if name != "imagenet":
        m.load_state_dict(torch.load(f"{MODEL_DIR}/model_{name}.pt", map_location="cpu"))
    return m.eval().to(device)


@torch.no_grad()
def extract(m, paths):
    body = nn.Sequential(*list(m.children())[:-2])          # up to layer4: (N, 2048, 7, 7)
    A, M = [], []
    for i in range(0, len(paths), 16):
        x = torch.stack([tfm(Image.open(p).convert("RGB")) for p in paths[i:i + 16]]).to(device)
        fm = (body(x) + body(torch.flip(x, dims=[3]))) / 2   # flip test-time augmentation
        A.append(fm.mean((2, 3)).cpu().numpy()); M.append(fm.amax((2, 3)).cpu().numpy())
    return np.vstack(A), np.vstack(M)


feats = {}
for n in NETS:
    f = f"{CACHE}/{n}.npz"
    if not os.path.exists(f):
        m = make(n)
        oa, om = extract(m, own_p); ia, im = extract(m, oi_p)
        np.savez(f, oa=oa, om=om, ia=ia, im=im)
        del m
        if device.type == "mps":
            torch.mps.empty_cache()
        time.sleep(5)                                       # let the laptop cool a little
    feats[n] = dict(np.load(f))
print("features ready for", len(feats), "networks")


def hand(path):
    a = np.asarray(Image.open(path).convert("RGB").resize((224, 224)), dtype=np.float32) / 255
    l = a.mean(2); hsv_s = (a.max(2) - a.min(2)) / (a.max(2) + 1e-6)
    blk = l.reshape(14, 16, 14, 16).mean((1, 3))           # 16x16 blocks: local bright patches
    return [float((l > 0.95).mean()), float((l > 0.85).mean()), l.mean(), l.std(), float(np.percentile(l, 99)),
            float(blk.max() - np.median(blk)), float(blk.std()), float(hsv_s.mean())]


H_own = np.array([hand(p) for p in own_p]); H_oi = np.array([hand(p) for p in oi_p])

y_own = (own["rating"] >= 3).astype(int).values
y3 = (oi["rating"] >= 3).astype(int).values
in1 = (own["set"] == "set1").values; in2 = (own["set"] == "set2").values
pieces = own["piece"].values


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced"))


def pair_data(X, r, groups):
    D, L = [], []
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        for i in idx:
            for j in idx:
                if i < j and r[i] != r[j]:
                    D.append(X[i] - X[j]); L.append(int(r[i] > r[j]))
                    D.append(X[j] - X[i]); L.append(int(r[j] > r[i]))
    return np.array(D), np.array(L)


class Ranker:
    """Logistic regression on within-piece differences; score = w . x (higher = more glare)."""
    def fit(self, X, r, groups):
        self.sc = StandardScaler().fit(X)
        D, L = pair_data(self.sc.transform(X), r, groups)
        self.lr = LogisticRegression(C=0.05, max_iter=5000, fit_intercept=False).fit(D, L)
        return self

    def score(self, X):
        return self.sc.transform(X) @ self.lr.coef_.ravel()


def rank_metrics(df, s):
    hits = n = 0; picks = []
    for p in df["piece"].unique():
        idx = np.where(df["piece"].values == p)[0]; r = df["rating"].values[idx]; ss = s[idx]
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                if r[i] != r[j]:
                    n += 1; hits += 0.5 if ss[i] == ss[j] else float((ss[i] < ss[j]) == (r[i] < r[j]))
        if r.max() > r.min():
            picks.append(r[np.argmin(ss)])
    return hits / max(n, 1), np.mean(picks)


def evaluate(name, Xo, Xi, kind="logistic"):
    """Returns metrics for tests A, B, C plus the set 3 scores (for the ensemble and the bootstrap)."""
    out = dict(method=name)
    if kind == "logistic":
        s3 = logistic().fit(Xo, y_own).decision_function(Xi)
        s2 = logistic().fit(Xo[in1], y_own[in1]).decision_function(Xo[in2])
        lopo = np.zeros(len(own))
        for p in np.unique(pieces):
            te = pieces == p
            if len(set(y_own[~te])) == 2:
                lopo[te] = logistic().fit(Xo[~te], y_own[~te]).decision_function(Xo[te])
    else:
        r = own["rating"].values
        s3 = Ranker().fit(Xo, r, pieces).score(Xi)
        s2 = Ranker().fit(Xo[in1], r[in1], pieces[in1]).score(Xo[in2])
        lopo = np.zeros(len(own))
        for p in np.unique(pieces):
            te = pieces == p
            lopo[te] = Ranker().fit(Xo[~te], r[~te], pieces[~te]).score(Xo[te])
    d2 = own[in2].reset_index(drop=True)
    out.update(A_set3_auc=roc_auc_score(y3, s3), A_set3_spearman=spearmanr(s3, oi["rating"]).correlation,
               B_set2_auc=roc_auc_score(y_own[in2], s2), B_set2_spearman=spearmanr(s2, d2["rating"]).correlation)
    pa, pk = rank_metrics(own, lopo)
    out.update(C_lopo_pair=pa, C_lopo_pick=pk, C_lopo_spearman=spearmanr(lopo, own["rating"]).correlation)
    return out, s3


rows, s3_store = [], {}
# references (no real-data training)
for col, lab in [("late_layers", "ref: late_layers (chosen), synthetic only"), ("late_layers_lr1e-4_10ep", "ref: 10ep, synthetic only"),
                 ("bright_share", "ref: bright-pixel share")]:
    oc = col if col == "bright_share" else f"{col}_art"
    d2 = own[in2].reset_index(drop=True)
    pa, pk = rank_metrics(own, own[oc].values)
    rows.append(dict(method=lab, A_set3_auc=roc_auc_score(y3, oi[col]), A_set3_spearman=spearmanr(oi[col], oi["rating"]).correlation,
                     B_set2_auc=roc_auc_score(y_own[in2], d2[oc]), B_set2_spearman=spearmanr(d2[oc], d2["rating"]).correlation,
                     C_lopo_pair=pa, C_lopo_pick=pk, C_lopo_spearman=spearmanr(own[oc], own["rating"]).correlation))
    s3_store[lab] = oi[col].values

r_h, s = evaluate("hand features only (8)", H_own, H_oi); rows.append(r_h); s3_store[r_h["method"]] = s
r_h, s = evaluate("hand features only, ranking head", H_own, H_oi, "rank"); rows.append(r_h); s3_store[r_h["method"]] = s

for n in NETS:
    F = feats[n]
    for lab, Xo, Xi, kind in [("1 avg", F["oa"], F["ia"], "logistic"),
                              ("2 avg+max", np.hstack([F["oa"], F["om"]]), np.hstack([F["ia"], F["im"]]), "logistic"),
                              ("3 avg+hand", np.hstack([F["oa"], H_own * 1.0]), np.hstack([F["ia"], H_oi]), "logistic"),
                              ("4 ranking head, avg", F["oa"], F["ia"], "rank")]:
        r_, s = evaluate(f"{lab} | {n}", Xo, Xi, kind); rows.append(r_); s3_store[r_["method"]] = s
    print("done", n, flush=True)

res = pd.DataFrame(rows)


# 5 ensembles over the synthetic-trained networks (mean of z-scored set-3 scores), per method family
def z(x): return (x - x.mean()) / (x.std() + 1e-9)
syn = [n for n in NETS if n != "imagenet"]
for fam in ["1 avg", "2 avg+max", "3 avg+hand", "4 ranking head, avg"]:
    s = np.mean([z(s3_store[f"{fam} | {n}"]) for n in syn], axis=0)
    rows.append(dict(method=f"5 ensemble of 8 networks: {fam}", A_set3_auc=roc_auc_score(y3, s), A_set3_spearman=spearmanr(s, oi["rating"]).correlation))
    s3_store[rows[-1]["method"]] = s
res = pd.DataFrame(rows)

# bootstrap 95% interval for set 3 AUC gain over the 10ep synthetic-only score
rng = np.random.RandomState(SEED)
base = s3_store["ref: 10ep, synthetic only"]
idxs = [i for i in (rng.randint(0, len(y3), len(y3)) for _ in range(1000)) if len(set(y3[i])) == 2]
def gain_ci(s):
    d = [roc_auc_score(y3[i], s[i]) - roc_auc_score(y3[i], base[i]) for i in idxs]
    return f"[{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]"
def auc_ci(s):
    a = [roc_auc_score(y3[i], s[i]) for i in idxs]
    return f"[{np.percentile(a, 2.5):.2f}, {np.percentile(a, 97.5):.2f}]"
res["A_set3_auc_95ci"] = [auc_ci(s3_store[m]) for m in res["method"]]
res["A_gain_vs_10ep_95ci"] = [gain_ci(s3_store[m]) for m in res["method"]]
res = res.round(3)
res.to_csv(f"{OUT}/real_data_experiments.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_rows", 200)
print(res.to_string(index=False))
