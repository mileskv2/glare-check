"""Can a little real data fix what synthetic training could not?  (exploratory, run on the laptop)

1. Rebuild the `art` crops of my own photos from the corners saved in real_scores_own.csv
   (same code as the notebook), and check the rebuilt crops give the same scores as the notebook.
2. Extract 2048-d ResNet features (the layer before the head) for own photos and Open Images crops,
   from (a) plain ImageNet ResNet-50 and (b) the synthetic-trained late_layers_lr1e-4_10ep model.
3. Train only a new final layer on REAL photos (logistic regression for glare 3+, ridge for the rating),
   tested on photos of pieces it never saw:
     - train set 1 -> test set 2 and set 3
     - train set 1 + set 2 -> test set 3
     - leave-one-piece-out over sets 1 + 2
4. A simple combination: synthetic model score + bright-pixel share (rank average).
Outputs: results/real_finetune_results.csv and printed tables.
"""
import json, os, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
GLARE_WORK = os.environ.get("GLARE_WORK", os.path.expanduser("~/glare_work"))  # working folder for data, crops and weights
OUT = os.path.join(HERE, "..", "results")
MODEL_DIR = os.path.join(GLARE_WORK, "Deep_Learning_Final_Glare")
OI_DIR = os.path.join(GLARE_WORK, "openimages/upload/openimages")
CROP_DIR = os.path.join(GLARE_WORK, "own_crops_art"); os.makedirs(CROP_DIR, exist_ok=True)
torch.set_num_threads(4)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

nb = json.load(open(os.path.join(HERE, "..", "glare_check.ipynb")))
helper = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "def refine_quad" in "".join(c["source"]))
DETECT_SIDE, INNER_SHRINK, FRAME_QUERIES = 900, 0.07, ["a picture frame"]
exec(helper)

own = pd.read_csv(f"{OUT}/real_scores_own.csv")
oi = pd.read_csv(f"{OUT}/real_scores_openimages.csv")
raw = {}
for d in ("real_photos", "MorePhotos_jpg"):
    for f in os.listdir(f"{HERE}/{d}"):
        raw[os.path.splitext(f)[0]] = f"{HERE}/{d}/{f}"

# 1. rebuild crops
for f, q in zip(own["file"], own["quad"]):
    p = f"{CROP_DIR}/{f}.jpg"
    if not os.path.exists(p):
        img = load_photo(raw[f])
        inner_crop(warp_quad(img, np.array(json.loads(q), dtype=np.float32))).save(p, quality=92)
own_paths = [f"{CROP_DIR}/{f}.jpg" for f in own["file"]]
oi_paths = [f"{OI_DIR}/art/{i}.jpg" for i in oi["image_id"]]

tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                          transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def make(name):
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(2048, 2)
    if name != "imagenet":
        m.load_state_dict(torch.load(f"{MODEL_DIR}/model_{name}.pt", map_location="cpu"))
    return m.eval().to(device)


@torch.no_grad()
def feats_and_score(m, paths):
    body = nn.Sequential(*list(m.children())[:-1])
    F, S = [], []
    for i in range(0, len(paths), 16):
        x = torch.stack([tfm(Image.open(p).convert("RGB")) for p in paths[i:i + 16]]).to(device)
        f = body(x).flatten(1)
        o = m.fc(f)
        F.append(f.cpu().numpy()); S.append((o[:, 1] - o[:, 0]).cpu().numpy())
    return np.vstack(F), np.concatenate(S)


feats = {}
for name in ["late_layers_lr1e-4_10ep", "imagenet"]:
    m = make(name)
    fo, so = feats_and_score(m, own_paths)
    fi, si = feats_and_score(m, oi_paths)
    feats[name] = (fo, fi)
    if name != "imagenet":
        r = spearmanr(so, own[f"{name}_art"]).correlation
        print(f"check: rebuilt crops vs notebook scores for {name}: Spearman {r:.3f}, "
              f"mean abs diff {np.abs(so - own[f'{name}_art']).mean():.3f}")
    del m
    if device.type == "mps":
        torch.mps.empty_cache()


# metrics
def metrics(df, s, bad=3):
    y = (df["rating"].values >= bad).astype(int)
    auc = roc_auc_score(y, s) if len(set(y)) == 2 else np.nan
    rho = spearmanr(s, df["rating"]).correlation
    out = dict(auc=auc, spearman=rho)
    if "piece" in df:
        hits = n = 0; picks = []
        for p in df["piece"].unique():
            idx = np.where(df["piece"].values == p)[0]; r = df["rating"].values[idx]; ss = s[idx]
            for i in range(len(idx)):
                for j in range(i + 1, len(idx)):
                    if r[i] != r[j]:
                        n += 1; hits += 0.5 if ss[i] == ss[j] else float((ss[i] < ss[j]) == (r[i] < r[j]))
            if r.max() > r.min():
                picks.append(r[np.argmin(ss)])
        out.update(pair_acc=hits / max(n, 1), pick=np.mean(picks) if picks else np.nan)
    return out


def head(kind):
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced"))
    return make_pipeline(StandardScaler(), Ridge(alpha=300.0))


def fit_score(kind, Xtr, dtr, Xte):
    h = head(kind)
    if kind == "logistic":
        h.fit(Xtr, (dtr["rating"].values >= 3).astype(int))
        return h.decision_function(Xte)
    h.fit(Xtr, dtr["rating"].values)
    return h.predict(Xte)


s1 = (own["set"] == "set1").values; s2 = (own["set"] == "set2").values
rows = []
def add(setup, test, feat, kind, df, s):
    r = metrics(df, s); r.update(setup=setup, test=test, features=feat, head=kind); rows.append(r)

# references: the synthetic models as they are, and bright-pixel share
for col, lab in [("late_layers_art", "late_layers (chosen, synthetic only)"), ("late_layers_lr1e-4_10ep_art", "10ep (synthetic only)"), ("bright_share", "bright-pixel share")]:
    add("reference", "set 2", lab, "-", own[s2].reset_index(drop=True), own.loc[s2, col].values)
    oc = col.replace("_art", "")
    add("reference", "set 3", lab, "-", oi, oi[oc].values)

for feat, (fo, fi) in feats.items():
    for kind in ("logistic", "ridge"):
        # train set 1 -> set 2, set 3
        add("train set 1", "set 2", feat, kind, own[s2].reset_index(drop=True), fit_score(kind, fo[s1], own[s1], fo[s2]))
        add("train set 1", "set 3", feat, kind, oi, fit_score(kind, fo[s1], own[s1], fi))
        # train sets 1+2 -> set 3
        add("train sets 1+2", "set 3", feat, kind, oi, fit_score(kind, fo, own, fi))
        # leave one piece out over sets 1+2
        pred = np.zeros(len(own))
        for p in own["piece"].unique():
            te = (own["piece"] == p).values
            pred[te] = fit_score(kind, fo[~te], own[~te], fo[te])
        add("leave-one-piece-out", "sets 1+2", feat, kind, own, pred)
        add("leave-one-piece-out", "set 2 part", feat, kind, own[s2].reset_index(drop=True), pred[s2])

# combination: rank average of synthetic model and bright share
def rk(x): return pd.Series(x).rank(pct=True).values
add("combination", "set 2", "rank avg: 10ep + bright share", "-", own[s2].reset_index(drop=True),
    rk(own.loc[s2, "late_layers_lr1e-4_10ep_art"].values) + rk(own.loc[s2, "bright_share"].values))
add("combination", "set 3", "rank avg: 10ep + bright share", "-", oi, rk(oi["late_layers_lr1e-4_10ep"].values) + rk(oi["bright_share"].values))
add("combination", "set 2", "rank avg: late_layers + bright share", "-", own[s2].reset_index(drop=True),
    rk(own.loc[s2, "late_layers_art"].values) + rk(own.loc[s2, "bright_share"].values))
add("combination", "set 3", "rank avg: late_layers + bright share", "-", oi, rk(oi["late_layers"].values) + rk(oi["bright_share"].values))

res = pd.DataFrame(rows)[["setup", "test", "features", "head", "auc", "spearman", "pair_acc", "pick"]].round(3)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 40)
print(res.to_string(index=False))
res.to_csv(f"{OUT}/real_finetune_results.csv", index=False)
