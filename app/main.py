"""Food-101 classifier service - FA23-BCS-050.

GET  /accuracy  -> metrics of the model inside this image (from metrics.json)
POST /predict   -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "model"))
ACCURACY_FIELDS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

# ------------------------------------------------------------------ model ---
_ckpt = torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=False)
CLASSES = _ckpt["classes"]
STORE, IMG = _ckpt.get("store", 176), _ckpt.get("img", 224)
MEAN = torch.tensor(_ckpt.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1) * 255
STD = torch.tensor(_ckpt.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1) * 255

model = torchvision.models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(_ckpt["state_dict"])
model.eval()
del _ckpt

METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())


# ---------------------------------------------------------- preprocessing ---
# Same as load_small() + to_input(train=False) in kaggle/train.py, so the
# service sees images exactly the way the test evaluation did.
def load_small(src, size=STORE):
    im = Image.open(src)
    im.draft("RGB", (size, size))
    im = im.convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR)
    l, t = (nw - size) // 2, (nh - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


def to_input(arr):
    x = torch.from_numpy(np.array(arr)).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


# -------------------------------------------------------------------- API ---
app = FastAPI(title="Food-101 classifier (FA23-BCS-050)")


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in ACCURACY_FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    try:
        arr = load_small(io.BytesIO(data))
    except Exception:
        raise HTTPException(status_code=400, detail="could not read the uploaded image")
    with torch.inference_mode():
        probs = model(to_input(arr)).softmax(1)[0]
    conf, idx = probs.max(0)
    return {"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)}


@app.get("/health")
def health():
    return {"status": "ok", "model_version": METRICS.get("model_version")}
