"""Build the Open Images test set (Section 7) on the laptop, so Colab only has to do the labelling.

Steps (same method as notebook Section 7):
  1. frame_ids.csv: every Open Images train photo with a human-verified "Picture frame" label
     (made with: curl <label file> | grep ',/m/06z37_,1$'), about 1,700 photos.
  2. Randomly pick N_POOL of them and download (longest side 900 px).
  3. CLIP sorts them (glare / no glare / not a framed picture). CLIP only decides which photos are
     looked at, never the label.
  4. Candidates: top CLIP glare, top CLIP no-glare, and a random sample (the `source` column).
  5. Each candidate goes through the same frame pipeline as my own photos (OWL-ViT, corner fit,
     perspective warp, 7% inner crop), using the code copied from the notebook (cell 6.0).

Output folder (the notebook reads it from <project folder>/openimages):
  $GLARE_WORK/openimages/upload/openimages/{photos,frame,art}/<id>.jpg and candidates.csv
"""
import io, json, os, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image, ImageOps

SEED = 42
N_POOL = 600
N_TOP_GLARE, N_TOP_CLEAN, N_RANDOM = 60, 20, 40
GLARE_WORK = os.environ.get("GLARE_WORK", os.path.expanduser("~/glare_work"))  # working folder for data, crops and weights
WORK = os.path.join(GLARE_WORK, "openimages")
POOL = f"{WORK}/pool"
OUT = f"{WORK}/upload/openimages"
HERE = os.path.dirname(os.path.abspath(__file__))
for d in (POOL, f"{OUT}/photos", f"{OUT}/frame", f"{OUT}/art"):
    os.makedirs(d, exist_ok=True)

# crop helpers: taken from the notebook so the crops match Section 6 exactly
import cv2
import glob
nb = json.load(open(os.path.join(HERE, "..", "glare_check.ipynb")))
helper_src = next("".join(c["source"]) for c in nb["cells"]
                  if c["cell_type"] == "code" and "def refine_quad" in "".join(c["source"]))
DETECT_SIDE, INNER_SHRINK = 900, 0.07
FRAME_QUERIES = ["a picture frame", "a framed picture"]
exec(helper_src)        # defines load_photo, detect_frame_box, refine_quad, warp_quad, inner_crop

# 1-2. pick and download
ids = pd.read_csv(f"{WORK}/frame_ids.csv", header=None, names=["image_id", "source", "label", "conf"])["image_id"].unique()
print(f"Picture frame photos in Open Images train: {len(ids)}")
pool_ids = list(np.random.RandomState(SEED).choice(ids, min(N_POOL, len(ids)), replace=False))


def fetch(image_id):
    path = f"{POOL}/{image_id}.jpg"
    if os.path.exists(path):
        return image_id
    try:
        r = requests.get(f"https://s3.amazonaws.com/open-images-dataset/train/{image_id}.jpg", timeout=30)
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert("RGB")
        img.thumbnail((DETECT_SIDE, DETECT_SIDE))
        img.save(path, quality=92)
        return image_id
    except Exception:
        return None


with ThreadPoolExecutor(16) as ex:
    got = [i for i in ex.map(fetch, pool_ids) if i]
print(f"downloaded {len(got)} of {len(pool_ids)}")

# 3. CLIP
from transformers import CLIPModel, CLIPProcessor, pipeline
torch.set_num_threads(4)
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
prompts = ["a photo of a framed picture with glass reflections and glare on it",
           "a photo of a framed picture with no reflections",
           "a photo of something that is not a framed picture"]
probs = []
with torch.no_grad():
    for i in range(0, len(got), 32):
        batch = [Image.open(f"{POOL}/{x}.jpg") for x in got[i:i + 32]]
        inp = proc(text=prompts, images=batch, return_tensors="pt", padding=True)
        probs.append(clip(**inp).logits_per_image.softmax(dim=1).numpy())
probs = np.vstack(probs)
clip_df = pd.DataFrame({"image_id": got, "p_glare": probs[:, 0], "p_clean": probs[:, 1], "p_other": probs[:, 2]})
clip_df.to_csv(f"{WORK}/clip_scores.csv", index=False)
del clip

# 4. candidates
likely = clip_df[clip_df["p_other"] < 0.5]
top_glare = likely.nlargest(N_TOP_GLARE, "p_glare").assign(source="clip_top_glare")
top_clean = likely.drop(top_glare.index).nlargest(N_TOP_CLEAN, "p_clean").assign(source="clip_top_clean")
rest = clip_df[~clip_df["image_id"].isin(set(top_glare["image_id"]) | set(top_clean["image_id"]))]
rand = rest.sample(N_RANDOM, random_state=SEED).assign(source="random")
cands = pd.concat([top_glare, top_clean, rand]).sample(frac=1, random_state=SEED).reset_index(drop=True)
print(cands["source"].value_counts().to_string())

# 5. frame pipeline
detector = pipeline("zero-shot-object-detection", model="google/owlvit-base-patch32", device="cpu")
rows = []
for k, iid in enumerate(cands["image_id"]):
    img = load_photo(f"{POOL}/{iid}.jpg")
    img.save(f"{OUT}/photos/{iid}.jpg", quality=90)
    box, score = detect_frame_box(detector, img)
    if box is None:
        rows.append(dict(image_id=iid, score=0.0, method="none", quad="", box=""))
        continue
    quad, how = refine_quad(img, box)
    frame_img = warp_quad(img, quad)
    frame_img.save(f"{OUT}/frame/{iid}.jpg", quality=92)
    inner_crop(frame_img).save(f"{OUT}/art/{iid}.jpg", quality=92)
    rows.append(dict(image_id=iid, score=round(score, 3), method=how,
                     quad=json.dumps(quad.round(1).tolist()), box=json.dumps([round(b, 1) for b in box])))
    if k % 20 == 0:
        print(f"cropped {k + 1}/{len(cands)}", flush=True)
cands = cands.merge(pd.DataFrame(rows), on="image_id")
cands.to_csv(f"{OUT}/candidates.csv", index=False)
print(cands["method"].value_counts().to_string())
print(f"done. Output: {OUT}")
