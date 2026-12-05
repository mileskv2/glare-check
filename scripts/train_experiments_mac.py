"""Train the Section 9 experiments on a laptop (Apple GPU, CUDA or CPU), outside the notebook.

Usage:
    python train_experiments_mac.py --folder /path/to/Deep_Learning_Final_Glare [--only NAME ...] [--throttle 0.4] [--cooldown 5]

The folder must contain wikiart_224_cache.zip, wikiart_meta.csv and history.json (copy them from the Drive folder).
Results are written to the same folder: model_<name>.pt and history.json. Progress is saved after every epoch,
so an interrupted run resumes when you start it again. Generated from the notebook so the code matches the notebook.
"""
import argparse, os, sys, json, time, random, shutil, zipfile, urllib.request
import numpy as np, pandas as pd
from PIL import Image, ImageFilter, ImageDraw
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

ap = argparse.ArgumentParser()
ap.add_argument("--folder", required=True, help="local copy of the Drive project folder")
ap.add_argument("--only", nargs="*", default=None, help="experiment names to train (default: all, in priority order)")
ap.add_argument("--throttle", type=float, default=0.0, help="seconds to pause after every training batch (keeps the laptop cooler; 0.4 is roughly 25 percent slower)")
ap.add_argument("--cooldown", type=float, default=0.0, help="minutes to pause between experiments")
ap.add_argument("--bench", action="store_true", help="time a few batches, print the projected minutes per experiment, and stop")
ap.add_argument("--local", default=None, help="scratch folder for the unzipped images and COCO (default: <folder>/../scratch_data)")
args = ap.parse_args()
SMOKE = bool(os.environ.get("SMOKE"))
THROTTLE = args.throttle
DRIVE_DIR = os.path.abspath(args.folder)
LOCAL_DIR = os.path.abspath(args.local or os.path.join(DRIVE_DIR, "..", "scratch_data"))
ART_DIR, COCO_DIR = f"{LOCAL_DIR}/wikiart_224", f"{LOCAL_DIR}/coco_val2017"
os.makedirs(ART_DIR, exist_ok=True); os.makedirs(COCO_DIR, exist_ok=True)
IMG_SIZE = 224
N_TRAIN, N_VAL, N_TEST = (80, 30, 30) if SMOKE else (10_000, 2_000, 2_000)
STRONG_MIN, G_MAX, V_STRONG, SEED = 0.3, 0.6, 0.03, 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): device = torch.device("cuda")
elif torch.backends.mps.is_available(): device = torch.device("mps")
else: device = torch.device("cpu")
print("device:", device, "| throttle:", THROTTLE, "s per batch | cooldown:", args.cooldown, "min", flush=True)

# paintings from the cache (same files and split as the notebook)
if not os.listdir(ART_DIR):
    with zipfile.ZipFile(f"{DRIVE_DIR}/wikiart_224_cache.zip") as z:
        z.extractall(ART_DIR)
meta = pd.read_csv(f"{DRIVE_DIR}/wikiart_meta.csv")
print("paintings in cache:", len(meta))

if not os.path.exists(f"{COCO_DIR}/val2017"):
    os.makedirs(COCO_DIR, exist_ok=True)
    urllib.request.urlretrieve("http://images.cocodataset.org/zips/val2017.zip", f"{COCO_DIR}/val2017.zip")
    with zipfile.ZipFile(f"{COCO_DIR}/val2017.zip") as z:
        z.extractall(COCO_DIR)

coco_paths = sorted(f"{COCO_DIR}/val2017/{f}" for f in os.listdir(f"{COCO_DIR}/val2017") if f.endswith(".jpg"))
# smaller copies make every training batch cheaper (the reflections are blurred anyway)
SMALL_DIR = f"{COCO_DIR}/small"
os.makedirs(SMALL_DIR, exist_ok=True)
small_paths = []
for p in coco_paths:
    q = f"{SMALL_DIR}/{os.path.basename(p)}"
    if not os.path.exists(q):
        im = Image.open(p).convert("RGB")
        im.thumbnail((320, 320))
        im.save(q, quality=92)
    small_paths.append(q)
coco_paths = small_paths
print("COCO reflection photos:", len(coco_paths))

rng = np.random.RandomState(SEED)
coco_shuffled = [coco_paths[i] for i in rng.permutation(len(coco_paths))]
refl_pools = {"train": coco_shuffled[:3500],
              "val":   coco_shuffled[3500:4250],
              "test":  coco_shuffled[4250:]}
print({k: len(v) for k, v in refl_pools.items()})

def reflection_layer(refl_img, rng):
    """Random crop, flip and blur of a scene photo."""
    w, h = refl_img.size
    scale = rng.uniform(0.5, 1.0)
    cw, ch = int(w * scale), int(h * scale)
    x0 = rng.randint(0, w - cw + 1)
    y0 = rng.randint(0, h - ch + 1)
    crop = refl_img.crop((x0, y0, x0 + cw, y0 + ch)).resize((IMG_SIZE, IMG_SIZE))
    if rng.rand() < 0.5:
        crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
    crop = crop.filter(ImageFilter.GaussianBlur(rng.uniform(1, 4)))
    return np.asarray(crop, dtype=np.float32) / 255

def add_reflection(art_img, refl_img, g, rng):
    """M = T + g*R - T*g*R, returned as a float array in 0..1."""
    T = np.asarray(art_img, dtype=np.float32) / 255
    R = reflection_layer(refl_img, rng)
    return np.clip(T + g * R - T * g * R, 0, 1)

def sample_severity(rng, group_probs=(0.4, 0.2, 0.4)):
    """Pick clean / weak / strong, then a strength inside that group."""
    group = rng.choice(3, p=group_probs)
    if group == 0:
        return 0.0
    if group == 1:
        return float(rng.uniform(0.05, STRONG_MIN))
    return float(rng.uniform(STRONG_MIN, G_MAX))

def severity_to_label(g, vis):
    # 0 = clean, 1 = visible reflection, -1 = reflection too faint to see (skipped for the binary task)
    if g == 0:
        return 0
    return 1 if vis >= V_STRONG else -1

_Y, _X = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32) / IMG_SIZE

def _soft(a, sigma):
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(sigma)), dtype=np.float32) / 255

def _scene_v2(refl_img, rng):
    """Most of an everyday photo, favouring its bright parts, out of focus."""
    w, h = refl_img.size
    s = rng.uniform(0.5, 1.0)
    cw, ch = int(w * s), int(h * s)
    x0, y0 = rng.randint(0, w - cw + 1), rng.randint(0, h - ch + 1)
    c = refl_img.crop((x0, y0, x0 + cw, y0 + ch)).resize((IMG_SIZE, IMG_SIZE))
    if rng.rand() < 0.5:
        c = c.transpose(Image.FLIP_LEFT_RIGHT)
    a = np.asarray(c, dtype=np.float32) / 255
    a = np.clip((a - 0.08) / 0.92, 0, 1) ** rng.uniform(0.9, 1.5)
    return _soft(a, rng.uniform(1.5, 4))

def _hotspots_v2(rng):
    """Lamp or window glare: soft, sometimes elongated, clipped at the centre. Rarer and smaller than in the first prototype."""
    H = np.zeros((IMG_SIZE, IMG_SIZE), np.float32)
    for _ in range(rng.choice([0, 1, 2], p=[0.55, 0.35, 0.10])):
        cx, cy = rng.uniform(0, 1, 2)
        sx = rng.uniform(0.04, 0.14); sy = sx * rng.uniform(1.0, 3.0); th = rng.uniform(0, np.pi)
        u = (_X - cx) * np.cos(th) + (_Y - cy) * np.sin(th)
        v = -(_X - cx) * np.sin(th) + (_Y - cy) * np.cos(th)
        H = np.maximum(H, np.clip(1.4 * np.exp(-(u ** 2 / (2 * sx ** 2) + v ** 2 / (2 * sy ** 2))), 0, 1))
    return H

def _window_v2(rng):
    """A bright window or doorway with frame bars, sheared a little."""
    if rng.rand() > 0.45:
        return np.zeros((IMG_SIZE, IMG_SIZE), np.float32)
    S = IMG_SIZE
    im = Image.new("L", (S, S), 0); d = ImageDraw.Draw(im)
    x0, y0 = rng.uniform(0.0, 0.5) * S, rng.uniform(0.0, 0.4) * S
    w, h = rng.uniform(0.2, 0.5) * S, rng.uniform(0.3, 0.6) * S
    sh = rng.uniform(-0.1, 0.1) * S
    d.polygon([(x0, y0), (x0 + w, y0 + sh), (x0 + w, y0 + h + sh), (x0, y0 + h)], fill=255)
    for k in range(rng.randint(0, 3)):
        xm = x0 + w * (k + 1) / (rng.randint(1, 3) + 1)
        d.line([(xm, y0), (xm, y0 + h)], fill=0, width=int(rng.uniform(3, 7)))
    return _soft(np.asarray(im, np.float32) / 255, rng.uniform(1.5, 3.5))

def _figure_v2(rng):
    """A large, fairly crisp dark figure (the person holding the phone) that blocks the reflected light."""
    if rng.rand() > 0.6:
        return np.ones((IMG_SIZE, IMG_SIZE), np.float32)
    S = IMG_SIZE
    im = Image.new("L", (S, S), 0); d = ImageDraw.Draw(im)
    cx, top = rng.uniform(0.2, 0.8) * S, rng.uniform(0.1, 0.45) * S
    r, sw = rng.uniform(0.08, 0.13) * S, rng.uniform(0.22, 0.38) * S
    d.ellipse([cx - r, top, cx + r, top + 2.3 * r], fill=255)
    neck = top + 2.2 * r
    d.polygon([(cx - r * 0.5, neck), (cx + r * 0.5, neck), (cx + sw, neck + r * 1.2),
               (cx + sw * 1.15, S), (cx - sw * 1.15, S), (cx - sw, neck + r * 1.2)], fill=255)
    sil = _soft(np.asarray(im, np.float32) / 255, rng.uniform(1.0, 2.5))
    return 1 - sil * rng.uniform(0.75, 0.97)

def add_reflection_v2(art_img, refl_img, g, rng):
    """Same signature as add_reflection. Returns a float array in 0..1."""
    T = np.asarray(art_img, dtype=np.float32) / 255
    scene = _scene_v2(refl_img, rng)
    ang = rng.uniform(0, 2 * np.pi)
    ramp = 0.5 + 0.5 * np.clip(((_X - 0.5) * np.cos(ang) + (_Y - 0.5) * np.sin(ang)) * rng.uniform(0.4, 1.2) + 0.5, 0, 1)
    if rng.rand() < 0.7:
        tint = np.array([1.0, rng.uniform(0.82, 1.0), rng.uniform(0.62, 0.95)], dtype=np.float32)    # warm room light
    else:
        tint = np.array([rng.uniform(0.8, 0.95), rng.uniform(0.9, 1.0), 1.0], dtype=np.float32)      # cool daylight
    R = rng.uniform(0.2, 0.5) * ramp[..., None] + rng.uniform(0.6, 1.2) * scene
    R = np.maximum(R, _window_v2(rng)[..., None])
    dx, dy = int(rng.randint(3, 10)) * rng.choice([-1, 1]), int(rng.randint(2, 8)) * rng.choice([-1, 1])
    R = R + 0.3 * np.roll(R, (dy, dx), axis=(0, 1))                  # second surface of the glass
    R = np.clip(R * ramp[..., None] * _figure_v2(rng)[..., None] * tint, 0, 1)
    M = T + g * R - T * g * R
    M = M + min(1.0, g * rng.uniform(0.8, 1.4)) * _hotspots_v2(rng)[..., None] * tint * (1 - M)
    M = np.clip(M, 0, 1)
    if rng.rand() < 0.5:                                              # exposure jitter: darken like an underexposed phone photo
        M = M * rng.uniform(0.35, 1.0)
    return M.astype(np.float32)



def _opening_v3(rng):
    """A lit doorway or window seen in the glass: hard-edged and close to white."""
    S = IMG_SIZE
    im = Image.new("L", (S, S), 0); d = ImageDraw.Draw(im)
    w, h = rng.uniform(0.18, 0.45) * S, rng.uniform(0.45, 1.0) * S
    x0 = rng.uniform(-0.05, 1.0) * S - w / 2
    y0 = rng.uniform(-0.1, 1.0 - h / S) * S
    sh = rng.uniform(-0.08, 0.08) * S
    d.polygon([(x0, y0), (x0 + w, y0 + sh), (x0 + w, y0 + h + sh), (x0, y0 + h)], fill=255)
    if rng.rand() < 0.4:                                   # window bars
        for k in range(rng.randint(1, 3)):
            xm = x0 + w * (k + 1) / 3
            d.line([(xm, y0), (xm, y0 + h)], fill=0, width=int(rng.uniform(2, 5)))
    a = _soft(np.asarray(im, np.float32) / 255, rng.uniform(0.4, 1.2))
    return a, (x0 + w / 2) / S

def _lamp_v3(rng):
    """A bright light source: clipped core plus a wide bloom."""
    cx, cy = rng.uniform(0.05, 0.95), rng.uniform(0.0, 0.7)
    core, halo = rng.uniform(0.03, 0.08), rng.uniform(0.15, 0.35)
    r2 = (_X - cx) ** 2 + (_Y - cy) ** 2
    return np.clip(1.6 * np.exp(-r2 / (2 * core ** 2)) + 0.55 * np.exp(-r2 / (2 * halo ** 2)), 0, 1)

def _phone_figure_v3(rng, cx=None):
    """A crisp dark silhouette with the phone held up at face height. 1 = no figure."""
    S = IMG_SIZE
    im = Image.new("L", (S, S), 0); d = ImageDraw.Draw(im)
    cx = (cx + rng.uniform(-0.12, 0.12) if cx is not None else rng.uniform(0.15, 0.85)) * S
    top = rng.uniform(0.05, 0.4) * S
    r, sw = rng.uniform(0.08, 0.14) * S, rng.uniform(0.2, 0.36) * S
    d.ellipse([cx - r, top, cx + r, top + 2.3 * r], fill=255)
    neck = top + 2.2 * r
    d.polygon([(cx - r * 0.5, neck), (cx + r * 0.5, neck), (cx + sw, neck + r * 1.2),
               (cx + sw * 1.15, S), (cx - sw * 1.15, S), (cx - sw, neck + r * 1.2)], fill=255)
    side = rng.choice([-1, 1])                              # raised arm and phone in front of the face
    px, py = cx + side * r * 0.3, top + r * 0.6
    d.line([(cx + side * sw * 0.8, neck + r * 1.3), (px + side * r * 0.4, py + r * 1.6)], fill=255, width=int(r * 0.7))
    d.rectangle([px - r * 0.55, py, px + r * 0.55, py + r * 1.6], fill=255)
    sil = _soft(np.asarray(im, np.float32) / 255, rng.uniform(0.5, 1.2))
    return 1 - sil * rng.uniform(0.85, 0.98)

def add_reflection_v3(art_img, refl_img, g, rng):
    """Intense glare, matched to my worst photos: a near-white lit doorway or window, a lamp with bloom,
    a sharp room reflection and a crisp dark figure. Same signature as add_reflection. g = 0 stays clean."""
    T = np.asarray(art_img, dtype=np.float32) / 255
    if g <= 0:                                                     # clean images: same as v2 (including its exposure jitter)
        return add_reflection_v2(art_img, refl_img, g, rng)
    s = float(np.clip(g / G_MAX, 0, 1)) ** 0.5                    # how much of the intense layer is shown, 0..1
    tint = (np.array([1.0, rng.uniform(0.85, 1.0), rng.uniform(0.65, 0.95)], np.float32) if rng.rand() < 0.7
            else np.array([rng.uniform(0.85, 0.95), rng.uniform(0.92, 1.0), 1.0], np.float32))
    w, h = refl_img.size                                           # sharp, bright room reflection
    c = refl_img.crop((0, 0, w, h)).resize((IMG_SIZE, IMG_SIZE))
    if rng.rand() < 0.5:
        c = c.transpose(Image.FLIP_LEFT_RIGHT)
    scene = np.asarray(c, np.float32) / 255
    scene = 0.5 * scene + 0.5 * scene.mean(axis=2, keepdims=True)             # rooms reflect mostly dull colours
    scene = _soft(np.clip(scene * rng.uniform(0.9, 1.3), 0, 1), rng.uniform(0.5, 1.5))
    ang = rng.uniform(0, 2 * np.pi)
    ramp = np.clip(((_X - 0.5) * np.cos(ang) + (_Y - 0.5) * np.sin(ang)) * rng.uniform(0.6, 1.4) + 0.6, 0.2, 1)
    R = rng.uniform(0.3, 0.6) * ramp[..., None] + rng.uniform(0.3, 0.7) * scene
    light, cx = np.zeros((IMG_SIZE, IMG_SIZE), np.float32), None
    if rng.rand() < 0.75:
        light, cx = _opening_v3(rng)
        cx = cx if rng.rand() < 0.7 else None                                 # usually the photographer stands in front of the light
    if rng.rand() < 0.5 or not light.any():
        light = np.maximum(light, _lamp_v3(rng))
    fig = _phone_figure_v3(rng, cx) if rng.rand() < 0.75 else np.ones((IMG_SIZE, IMG_SIZE), np.float32)
    R = np.clip(R * fig[..., None] * tint, 0, 1)
    M = T + g * R - T * g * R                                      # same screen blend as v1 and v2
    L = (s * rng.uniform(0.92, 1.0) * light * fig)[..., None] * (0.5 + 0.5 * tint)
    M = M + L * (1 - M)                                            # the light source nearly replaces the painting
    if rng.rand() < 0.7:                                           # camera exposes for the light: the rest goes darker
        M = M * (1 - 0.6 * s * rng.uniform(0.3, 1.0) * (1 - light[..., None]))
    return np.clip(M, 0, 1).astype(np.float32)

def add_reflection_mix(art_img, refl_img, g, rng):
    """Half v2 (everyday reflections), half v3 (intense glare)."""
    return (add_reflection_v3 if rng.rand() < 0.5 else add_reflection_v2)(art_img, refl_img, g, rng)



assert len(meta) >= N_TRAIN + N_VAL + N_TEST, 'cache has too few paintings'
ids = meta["id"].values.copy()
np.random.RandomState(SEED).shuffle(ids)
art_splits = {"train": ids[:N_TRAIN],
              "val":   ids[N_TRAIN:N_TRAIN + N_VAL],
              "test":  ids[N_TRAIN + N_VAL:N_TRAIN + N_VAL + N_TEST]}

# no painting may appear in two splits
assert not (set(art_splits["train"]) & set(art_splits["val"]))
assert not (set(art_splits["train"]) & set(art_splits["test"]))
assert not (set(art_splits["val"]) & set(art_splits["test"]))

pd.DataFrame([(s, i) for s, arr in art_splits.items() for i in arr],
             columns=["split", "id"]).to_csv(f"{DRIVE_DIR}/splits.csv", index=False)
print({k: len(v) for k, v in art_splits.items()})

imagenet_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
SPLIT_NUM = {"train": 0, "val": 1, "test": 2}
imagenet_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

def item_rng(split, idx, epoch=0, train=False):
    seed = SPLIT_NUM[split] * 10_000_000 + idx + (epoch * 100_003 if train else 0)
    return np.random.RandomState(seed % (2 ** 32))

class GlareDataset(Dataset):
    # One item = (image tensor, strength g, measured visibility vis, label).
    # group_probs = chance of (clean, weak, strong) strength. Use (0.5, 0, 0.5) for a pure binary task.
    # Label -1 (reflection too faint to see) must be masked out by the training loop.
    def __init__(self, split, group_probs=(0.4, 0.2, 0.4), reflect_fn=None):
        self.split = split
        self.train = (split == "train")
        self.art_ids = art_splits[split]
        self.refl_paths = refl_pools[split]
        self.group_probs = group_probs
        self.epoch = 0
        self.reflect_fn = reflect_fn or add_reflection     # add_reflection_v2 for the v2 experiment

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.art_ids)

    def load(self, idx):
        # raw float image (H, W, 3 in 0..1), strength, visibility, label, painting brightness
        rng = item_rng(self.split, idx, self.epoch, self.train)
        g = sample_severity(rng, self.group_probs)
        art = Image.open(f"{ART_DIR}/{self.art_ids[idx]:05d}.jpg").convert("RGB")
        T = np.asarray(art, dtype=np.float32) / 255
        if g == 0:
            img, vis = T, 0.0
        else:
            refl = Image.open(self.refl_paths[rng.randint(len(self.refl_paths))]).convert("RGB")
            img = self.reflect_fn(art, refl, g, rng)
            vis = float(np.abs(img - T).mean())
        return img, g, vis, severity_to_label(g, vis), float(T.mean())

    def __getitem__(self, idx):
        img, g, vis, label, _ = self.load(idx)
        x = imagenet_norm(torch.from_numpy(img).permute(2, 0, 1))
        return x, torch.tensor(g, dtype=torch.float32), torch.tensor(vis, dtype=torch.float32), label

import json, time
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

BATCH_SIZE = 32
NUM_EPOCHS = 3          # kept small to save Colab compute units
N_TRAIN_USE = 8000      # paintings used per epoch (of 10,000)
LR = 1e-3
BINARY = (0.5, 0.0, 0.5)    # clean / weak / strong mix for the binary task
VARIANTS = ["frozen", "late_layers", "unfrozen", "scratch"]

N_WORKERS = 0 if sys.platform == "darwin" else min(4, os.cpu_count())   # macOS cannot fork notebook workers

train_ds = GlareDataset("train", group_probs=BINARY)
train_ds.art_ids = train_ds.art_ids[:N_TRAIN_USE]
val_ds   = GlareDataset("val",   group_probs=BINARY)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=N_WORKERS)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=N_WORKERS)
print(f"train items: {len(train_ds)} | validation items: {len(val_ds)}")
if SMOKE:
    N_TRAIN_USE, NUM_EPOCHS = 64, 1
    train_ds = GlareDataset("train", group_probs=BINARY); train_ds.art_ids = train_ds.art_ids[:N_TRAIN_USE]
    val_ds = GlareDataset("val", group_probs=BINARY)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

def make_model(variant):
    weights = None if variant == "scratch" else models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights)

    if variant == "frozen":
        for p in model.parameters():
            p.requires_grad = False
    elif variant == "late_layers":
        for name, layer in model.named_children():
            if name not in ["layer3", "layer4"]:
                for p in layer.parameters():
                    p.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, 2)   # new head, always trainable
    return model.to(device)


criterion = nn.CrossEntropyLoss()
use_amp = (device.type == "cuda")           # half precision on the GPU: faster, same results in practice
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

def run_epoch(model, loader, optimizer=None, max_batches=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for i, (x, g, vis, y) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            keep = y >= 0                    # skip reflections too faint to see
            if keep.sum() == 0:
                continue
            x, y = x[keep].to(device), y[keep].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if THROTTLE:
                    time.sleep(THROTTLE)
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count
hist_path = f"{DRIVE_DIR}/history.json"
history = json.load(open(hist_path)) if os.path.exists(hist_path) else {}
def train_experiment(name, base, lr, reflect_fn=None, epochs=NUM_EPOCHS, seed=SEED, batch_size=BATCH_SIZE, ref=None):
    model_path = f"{DRIVE_DIR}/model_{name}.pt"
    if name in history and os.path.exists(model_path):
        print(f"{name}: already trained, skipping")
        return
    ds = GlareDataset("train", group_probs=BINARY, reflect_fn=reflect_fn)
    ds.art_ids = ds.art_ids[:N_TRAIN_USE]
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=N_WORKERS)
    torch.manual_seed(seed)
    model = make_model(base)
    opt = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    history[name], start = [], 0
    ckpt_path = f"{DRIVE_DIR}/ckpt_{name}.pt"
    if os.path.exists(ckpt_path):                       # resume after an interruption
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        history[name], start = ck["history"], ck["epoch"]
        print(f"{name}: resuming after epoch {start}/{epochs}")
    for epoch in range(start, epochs):
        ds.set_epoch(epoch)
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loader, opt)
        va_loss, va_acc = run_epoch(model, val_loader)
        history[name].append(dict(epoch=epoch + 1, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        print(f"{name:20} epoch {epoch + 1}/{epochs} | train loss {tr_loss:.3f} acc {tr_acc:.1%} | val loss {va_loss:.3f} acc {va_acc:.1%} | {time.time() - t0:.0f}s")
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), history=history[name], epoch=epoch + 1), ckpt_path)
    torch.save(model.state_dict(), model_path)
    json.dump(history, open(hist_path, "w"))
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    del model, opt
    if device.type == "mps":
        torch.mps.empty_cache()


EXPERIMENTS = {
    "late_layers_v2":     dict(base="late_layers", lr=1e-3, reflect_fn=add_reflection_v2),
    "late_layers_lr1e-4": dict(base="late_layers", lr=1e-4, reflect_fn=None),
    "late_layers_seed7":  dict(base="late_layers", lr=1e-3, reflect_fn=None, seed=7),     # same setup as late_layers, new random start: how big is run-to-run noise?
    "unfrozen_v2":        dict(base="unfrozen",    lr=1e-3, reflect_fn=add_reflection_v2),
    "unfrozen_lr1e-4":    dict(base="unfrozen",    lr=1e-4, reflect_fn=None),
    # added after the first five: epochs and batch size, on the best setting so far (late_layers, lr 1e-4). ref = the run they are compared with
    "late_layers_lr1e-4_10ep": dict(base="late_layers", lr=1e-4, reflect_fn=None, epochs=10, ref="late_layers_lr1e-4"),
    "late_layers_lr1e-4_bs16": dict(base="late_layers", lr=1e-4, reflect_fn=None, batch_size=16, ref="late_layers_lr1e-4"),
    "late_layers_lr1e-4_bs64": dict(base="late_layers", lr=1e-4, reflect_fn=None, batch_size=64, ref="late_layers_lr1e-4"),
    "late_layers_lr1e-4_mix":  dict(base="late_layers", lr=1e-4, reflect_fn=add_reflection_mix, ref="late_layers_lr1e-4"),   # half v2, half intense v3 (3.2)
}
if args.bench:
    bench_ds = GlareDataset("train", group_probs=BINARY, reflect_fn=add_reflection_v2)
    bench_ds.art_ids = bench_ds.art_ids[:N_TRAIN_USE]
    loader_b = DataLoader(bench_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=N_WORKERS)
    m = make_model("late_layers"); o = optim.Adam(filter(lambda p: p.requires_grad, m.parameters()), lr=1e-3)
    m.train(); times = []
    def forever():
        while True:
            yield from loader_b
    it = forever()
    for k in range(10):
        t0 = time.time(); x, g, vis, y = next(it); t_data = time.time() - t0
        keep = y >= 0; x, y = x[keep].to(device), y[keep].to(device)
        t1 = time.time(); loss = nn.CrossEntropyLoss()(m(x), y); o.zero_grad(); loss.backward(); o.step()
        if device.type == "mps": torch.mps.synchronize()
        times.append((t_data, time.time() - t1))
    d, c = np.mean([t[0] for t in times[2:]]), np.mean([t[1] for t in times[2:]])
    per_run = (d + c + THROTTLE) * (8000 // BATCH_SIZE) * 3 * 1.25 / 60        # 3 epochs; 1.25 covers validation and saving
    print(f"data {d:.2f}s + model {c:.2f}s + pause {THROTTLE:.2f}s per batch of {BATCH_SIZE}; one 3-epoch late_layers run is about {per_run:.0f} minutes on {device}")
    sys.exit(0)

names = args.only or list(EXPERIMENTS)
for n in names:
    if n not in EXPERIMENTS:
        sys.exit(f"unknown experiment {n}; choose from {list(EXPERIMENTS)}")
t_all = time.time()
for k, n in enumerate(names):
    print(f"=== {n} ({k + 1}/{len(names)}) | {(time.time() - t_all) / 60:.0f} min elapsed ===", flush=True)
    train_experiment(n, **EXPERIMENTS[n])
    if args.cooldown and k < len(names) - 1:
        print(f"cooling down for {args.cooldown} minutes", flush=True)
        time.sleep(args.cooldown * 60)
print(f"done in {(time.time() - t_all) / 60:.1f} minutes. Copy model_<name>.pt and history.json back to the Drive folder.", flush=True)
