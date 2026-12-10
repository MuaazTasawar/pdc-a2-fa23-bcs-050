"""Grader-style check of the running service.

Usage: python tools/check_app.py <app_url> <images_dir> <ids_file>
  images_dir contains <class>/<id>.jpg, ids_file lists class/id lines.
Prints /accuracy, then /predict accuracy on the listed images.
"""
import json, sys, urllib.request, uuid
from pathlib import Path


def post_image(url, path):
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; "
            f"filename=\"{path.name}\"\r\nContent-Type: image/jpeg\r\n\r\n").encode()
    body += path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url + "/predict", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def main():
    url, img_dir, ids_file = sys.argv[1].rstrip("/"), Path(sys.argv[2]), sys.argv[3]
    acc = json.load(urllib.request.urlopen(url + "/accuracy", timeout=30))
    print("/accuracy ->", acc)
    ids = [l.strip() for l in open(ids_file) if l.strip()]
    ok = n = 0
    for iid in ids:
        p = img_dir / f"{iid}.jpg"
        if not p.exists():
            continue
        r = post_image(url, p)
        n += 1
        ok += r["label"] == iid.split("/")[0]
    pred_acc = ok / max(1, n)
    gap = abs(pred_acc - acc["accuracy"]) * 100
    print(f"/predict accuracy on {n} images: {pred_acc:.3f}  (reported {acc['accuracy']:.4f}, gap {gap:.1f} pts)")
    print("PASS" if pred_acc >= 0.65 and gap <= 8 else "FAIL", "(needs >= 0.65 and within 8 pts)")


if __name__ == "__main__":
    main()
