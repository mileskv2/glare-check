"""Score phone photos of framed art for glare and reflections.

    python predict.py photo.jpg                 # one photo: glare score and keep / retake
    python predict.py shot1.jpg shot2.jpg ...   # several shots of the same piece: ranked, best first

Pipeline (same as the notebook): OWL-ViT finds the frame, GrabCut and a corner fit trace it, a perspective
warp straightens it, 7% is trimmed per side to leave the glass, and a ResNet-50 fine-tuned on synthetic
reflections gives the glare score = logit(reflection) - logit(clean). Higher means more glare.

Weights: download model_late_layers_lr1e-4_10ep.pt from the GitHub release and put it next to this file
(or pass --weights). They were trained on WikiArt images, which are for non-commercial research use only.

The threshold (+1.03) was chosen on my first photo set. On my held-out photos it caught every glare photo
but also rejected 66% of the good ones, so the ranking of several shots is more reliable than the
keep / retake decision.
"""
import argparse, os, sys
import numpy as np, torch, torch.nn as nn, cv2
from PIL import Image, ImageOps
from torchvision import models, transforms
from transformers import pipeline

DETECT_SIDE = 900          # long side used for detection and corner fitting
INNER_SHRINK = 0.07        # share of each side removed to get the glass area
FRAME_QUERIES = ["a picture frame", "a framed picture"]
THRESHOLD = 1.03
try:
    import pillow_heif; pillow_heif.register_heif_opener()      # iPhone HEIC photos
except ImportError:
    pass

# ---- frame finding, copied from the notebook (Section 6) ----
def load_photo(path, max_side=DETECT_SIDE):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    s = max_side / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return img


def detect_frame_box(detector, img):
    res = detector(img, candidate_labels=FRAME_QUERIES)
    if not res:
        return None, 0.0
    best = max(res, key=lambda d: d["score"])
    b = best["box"]
    box = (max(0, b["xmin"]), max(0, b["ymin"]), min(img.width, b["xmax"]), min(img.height, b["ymax"]))
    return box, float(best["score"])


def order_corners(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype=np.float32)


def quad_from_box(box):
    x0, y0, x1, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def refine_quad(img, box, pad=0.04):
    """GrabCut inside the detector box, then fit a four-corner polygon to the foreground."""
    arr = np.array(img)
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    X0, Y0, X1, Y1 = int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(W, x1 + px)), int(min(H, y1 + py))
    crop = cv2.cvtColor(arr[Y0:Y1, X0:X1], cv2.COLOR_RGB2BGR)
    h, w = crop.shape[:2]
    rect = (int(x0 - X0), int(y0 - Y0), int(x1 - x0), int(y1 - y0))
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(crop, mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return quad_from_box(box), "box"
    fg = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return quad_from_box(box), "box"
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    box_area = (x1 - x0) * (y1 - y0)
    if cv2.contourArea(hull) < 0.55 * box_area:
        return quad_from_box(box), "box"
    peri = cv2.arcLength(hull, True)
    quad, how = None, "minrect"
    for eps in np.linspace(0.01, 0.08, 15):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad, how = ap.reshape(4, 2).astype(np.float32), "polygon"
            break
    # a 4-corner polygon that cuts well inside the foreground would crop away artwork: use the
    # smallest rotated rectangle around the foreground instead
    if quad is not None and cv2.contourArea(quad) < 0.93 * cv2.contourArea(hull):
        quad, how = None, "minrect"
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    quad = order_corners(quad + np.array([X0, Y0], dtype=np.float32))
    if cv2.contourArea(quad) < 0.6 * box_area or cv2.contourArea(quad) > 1.3 * box_area:
        return quad_from_box(box), "box"
    return quad, how


def warp_quad(img, quad, out_long=1024):
    tl, tr, br, bl = quad
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    s = out_long / max(w, h)
    W, H = max(32, int(round(w * s))), max(32, int(round(h * s)))
    M = cv2.getPerspectiveTransform(quad, np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32))
    out = cv2.warpPerspective(np.array(img), M, (W, H), flags=cv2.INTER_AREA)
    return Image.fromarray(out)


def inner_crop(frame_img, shrink=INNER_SHRINK):
    W, H = frame_img.size
    dx, dy = int(W * shrink), int(H * shrink)
    return frame_img.crop((dx, dy, W - dx, H - dy))

# ---- scoring ----
def load_model(path, device):
    m = models.resnet50(); m.fc = nn.Linear(2048, 2)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(device).eval()


def glass_crop(detector, path):
    img = load_photo(path)
    box, conf = detect_frame_box(detector, img)
    if box is None:
        return img, 0.0                       # no frame found: score the whole photo
    quad, _ = refine_quad(img, box)
    return inner_crop(warp_quad(img, quad)), conf


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--weights", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_late_layers_lr1e-4_10ep.pt"))
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--save-crops", action="store_true", help="save the glass crop next to each photo")
    a = ap.parse_args()
    if not os.path.exists(a.weights):
        sys.exit(f"Weights not found: {a.weights}\nDownload model_late_layers_lr1e-4_10ep.pt from the GitHub release.")
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    detector = pipeline("zero-shot-object-detection", model="google/owlvit-base-patch32", device="cpu")
    model = load_model(a.weights, device)
    tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    rows = []
    for p in a.photos:
        crop, conf = glass_crop(detector, p)
        if a.save_crops:
            crop.save(os.path.splitext(p)[0] + "_glass.jpg", quality=92)
        with torch.no_grad():
            o = model(tfm(crop.convert("RGB")).unsqueeze(0).to(device))[0]
        rows.append((float(o[1] - o[0]), p, conf))
    rows.sort()
    for k, (score, p, conf) in enumerate(rows):
        decision = "retake" if score > a.threshold else "keep"
        frame = f"frame found ({conf:.2f})" if conf else "no frame found, scored the whole photo"
        best = "  <- best shot" if len(rows) > 1 and k == 0 else ""
        print(f"{score:+7.2f}  {decision:6}  {os.path.basename(p)}  [{frame}]{best}")


if __name__ == "__main__":
    main()
