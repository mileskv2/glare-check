"""Part 2 of the real-data experiments: fine-tune layer4 + head on REAL photos.

Configs (fixed in advance), 3 seeds each:
  a  start from late_layers_lr1e-4_10ep (synthetic training), brightness jitter ON
  b  start from late_layers_lr1e-4_10ep, brightness jitter OFF   (does exposure invariance matter?)
  c  start from plain ImageNet,             brightness jitter ON   (does synthetic pretraining help?)
Tests: A train on sets 1+2 -> set 3 (other people's photos); B train on set 1 -> set 2.
Training: layers up to layer3 frozen, layer4 lr 1e-4, head lr 1e-3, AdamW (weight decay 1e-4), 8 epochs, batch 16,
cross-entropy on glare (rating 3+) with balanced class weights. Augmentation: random resized crop (scale 0.6-1),
horizontal flip, and in a/c ColorJitter(brightness 0.4, contrast 0.2), which changes exposure without changing the label.
"""
import os, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
GLARE_WORK = os.environ.get("GLARE_WORK", os.path.expanduser("~/glare_work"))  # working folder for data, crops and weights
OUT = os.path.join(HERE, "..", "results")
MODEL_DIR = os.path.join(GLARE_WORK, "Deep_Learning_Final_Glare")
OI_DIR = os.path.join(GLARE_WORK, "openimages/upload/openimages")
OWN_CROPS = os.path.join(GLARE_WORK, "own_crops_art")
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(4)

own = pd.read_csv(f"{OUT}/real_scores_own.csv").merge(pd.read_csv(f"{OUT}/darkness_check.csv")[["file", "brightness"]], on="file")
oi = pd.read_csv(f"{OUT}/real_scores_openimages.csv")
load = lambda p: Image.open(p).convert("RGB").resize((256, 256))
own_img = [load(f"{OWN_CROPS}/{f}.jpg") for f in own["file"]]
oi_img = [load(f"{OI_DIR}/art/{i}.jpg") for i in oi["image_id"]]
y_own = (own["rating"] >= 3).astype(int).values
y3 = (oi["rating"] >= 3).astype(int).values
in1 = (own["set"] == "set1").values; in2 = (own["set"] == "set2").values
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
eval_t = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])


def train_t(jitter):
    t = [transforms.RandomResizedCrop(224, scale=(0.6, 1.0)), transforms.RandomHorizontalFlip()]
    if jitter:
        t.append(transforms.ColorJitter(brightness=0.4, contrast=0.2))
    return transforms.Compose(t + [transforms.ToTensor(), norm])


def build(init):
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2); m.fc = nn.Linear(2048, 2)
    if init != "imagenet":
        m.load_state_dict(torch.load(f"{MODEL_DIR}/model_{init}.pt", map_location="cpu"))
    for name, p in m.named_parameters():
        p.requires_grad = name.startswith("layer4") or name.startswith("fc")
    return m.to(device)


def train(init, jitter, seed, imgs, y, epochs=8, bs=16):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    m = build(init); tt = train_t(jitter)
    opt = torch.optim.AdamW([{"params": m.layer4.parameters(), "lr": 1e-4}, {"params": m.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    w = torch.tensor([len(y) / (2 * max(1, (y == 0).sum())), len(y) / (2 * max(1, (y == 1).sum()))], dtype=torch.float32, device=device)
    lossf = nn.CrossEntropyLoss(weight=w)
    for ep in range(epochs):
        m.train()
        for mod in [m.conv1, m.bn1, m.layer1, m.layer2, m.layer3]:
            mod.eval()                                   # keep frozen BatchNorm statistics fixed
        order = rng.permutation(len(y))
        for i in range(0, len(y), bs):
            b = order[i:i + bs]
            x = torch.stack([tt(imgs[k]) for k in b]).to(device)
            loss = lossf(m(x), torch.tensor(y[b], device=device))
            opt.zero_grad(); loss.backward(); opt.step()
            time.sleep(0.2)                              # gentle on the fanless laptop
    return m.eval()


@torch.no_grad()
def score(m, imgs):
    out = []
    for i in range(0, len(imgs), 32):
        o = m(torch.stack([eval_t(im) for im in imgs[i:i + 32]]).to(device))
        out.append((o[:, 1] - o[:, 0]).cpu().numpy())
    return np.concatenate(out)


def within(df, s, col):
    v = []
    for p in df["piece"].unique():
        idx = np.where(df["piece"].values == p)[0]
        if len(idx) >= 4 and len(set(df[col].values[idx])) > 1:
            v.append(spearmanr(s[idx], df[col].values[idx]).correlation)
    return np.nanmean(v)


def pair_acc(df, s):
    hits = n = 0
    for p in df["piece"].unique():
        idx = np.where(df["piece"].values == p)[0]; r = df["rating"].values[idx]; ss = s[idx]
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                if r[i] != r[j]:
                    n += 1; hits += 0.5 if ss[i] == ss[j] else float((ss[i] < ss[j]) == (r[i] < r[j]))
    return hits / max(n, 1)


CONFIGS = {"a: 10ep init, brightness jitter": ("late_layers_lr1e-4_10ep", True),
           "b: 10ep init, no jitter": ("late_layers_lr1e-4_10ep", False),
           "c: ImageNet init, brightness jitter": ("imagenet", True)}
LOG = f"{OUT}/real_finetune_layer4.csv"
done = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame()
rows = done.to_dict("records")
d2 = own[in2].reset_index(drop=True)
for cname, (init, jitter) in CONFIGS.items():
    for seed in (0, 1, 2):
        if len(done) and ((done["config"] == cname) & (done["seed"] == seed)).any():
            continue
        t0 = time.time()
        mA = train(init, jitter, seed, own_img, y_own)                         # A: all own photos -> set 3
        s3 = score(mA, oi_img); del mA
        mB = train(init, jitter, seed, [own_img[k] for k in np.where(in1)[0]], y_own[in1])   # B: set 1 -> set 2
        s2 = score(mB, [own_img[k] for k in np.where(in2)[0]]); del mB
        if device.type == "mps":
            torch.mps.empty_cache()
        rows.append(dict(config=cname, seed=seed, A_set3_auc=roc_auc_score(y3, s3), A_set3_spearman=spearmanr(s3, oi["rating"]).correlation,
                         B_set2_auc=roc_auc_score(y_own[in2], s2), B_set2_spearman=spearmanr(s2, d2["rating"]).correlation,
                         B_set2_pair=pair_acc(d2, s2), B_follows_brightness=within(d2, s2, "brightness"),
                         B_follows_rating=within(d2, s2, "rating"), minutes=(time.time() - t0) / 60))
        pd.DataFrame(rows).to_csv(LOG, index=False)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        time.sleep(30)                                   # cool down between runs

res = pd.DataFrame(rows)
summ = res.groupby("config")[["A_set3_auc", "A_set3_spearman", "B_set2_auc", "B_set2_spearman", "B_set2_pair", "B_follows_brightness", "B_follows_rating"]].agg(["mean", "std"]).round(3)
pd.set_option("display.width", 250)
print(summ.to_string())
summ.to_csv(f"{OUT}/real_finetune_layer4_summary.csv")
