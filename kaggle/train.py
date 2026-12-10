"""Food-101 trainer for Kaggle (GPU T4 x2) - FA23-BCS-050.

Runs as a Kaggle *script* kernel (pushed with `kaggle kernels push -p kaggle/`).
Two modes, chosen automatically:

  FIRST RUN  - no model.pt in the checkpoint dataset.
               ImageNet-pretrained ResNet-50, all of train.txt, 20 epochs.
               Also times one epoch on 1 GPU vs 2 GPUs (for the Speedup section).
  RETRAIN    - checkpoint dataset has model.pt.
               Load it, train 5 epochs on the new batch CSV + 30,000 random
               train.txt images, evaluate on test.txt.

Parallelism: PyTorch DistributedDataParallel (NCCL), one process per GPU.
Input pipeline: images are decoded ONCE (4 CPU processes) into a uint8 cache
(176x176) on local disk; augmentation (random-resized-crop to 224 + flip) runs
on the GPU, so the 4-vCPU Kaggle box does not starve the two T4s.

Outputs in /kaggle/working: model.pt, metrics.json, train_log.json
"""
import csv, json, os, random, socket, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as tmp
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# ----------------------------------------------------------------- config ---
STUDENT_ID = "FA23-BCS-050"
SEED, TRAIN_FRAC, TEST_FRAC = 1420256969, 0.7, 0.2   # from config/FA23-BCS-050.json

STORE = 176            # cached image size (short side resize + center crop)
IMG = 224              # network input size
BATCH_PER_GPU = 128
READ_THREADS = 24      # per decode process; 4 processes -> ~96 files in flight
SMOKE = False          # True = tiny quick run to test the pipeline end-to-end
TARGET_MINUTES = 60    # first run: pick 15-20 epochs so the whole run lands near this
FIRST = dict(epochs=20, lr=0.05, warmup=1, eval_every=1)
RETRAIN = dict(epochs=5, lr=0.005, warmup=0, eval_every=0, replay=30000)

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
CACHE = Path("/tmp/food_cache")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ------------------------------------------------------------ preprocessing ---
# The web app uses EXACTLY this function too (app/model.py), so /predict sees
# images the same way the test evaluation does.
def load_small(src, size=STORE):
    im = Image.open(src)
    im.draft("RGB", (size, size))          # fast JPEG DCT downscale, keeps >= size
    im = im.convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR)
    l, t = (nw - size) // 2, (nh - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


# ------------------------------------------------------------- locate data ---
def walk_files(root, skip=("images", "__MACOSX")):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in skip]
        for f in files:
            yield Path(d) / f


def find_food_root():
    for p in walk_files(INPUT):
        if p.name == "classes.txt" and p.parent.name == "meta" and (p.parent.parent / "images").is_dir():
            return p.parent.parent
    sys.exit("Food-101 (meta/ + images/) not found under /kaggle/input")


def split(seed, food_dir, tr=0.70, te=0.20):
    """Identical logic to split.py (Appendix A)."""
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


def gpu_count():
    """Ask torch in a CHILD process, so this process never initialises CUDA
    (keeps the parent free of CUDA state before the GPU workers start)."""
    code = ("import torch;n=torch.cuda.device_count();print(n);"
            "[print(torch.cuda.get_device_name(i)) for i in range(n)]")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    lines = r.stdout.split("\n")
    for name in lines[1:]:
        if name.strip():
            log("  device:", name.strip())
    if r.returncode != 0:
        log("gpu probe failed:", r.stderr[-500:])
        return 0
    return int(lines[0])


# --------------------------------------------------------------- the cache ---
_W = {}


def _init_worker(path, n, food):
    _W["arr"] = np.memmap(path, np.uint8, "r+", shape=(n, STORE, STORE, 3))
    _W["food"] = food


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _fill(job):
    """Kaggle's /kaggle/input is a network mount: each file open is slow, so
    fetch the bytes with many threads, then decode on this process's CPU."""
    import io
    from concurrent.futures import ThreadPoolExecutor
    start, ids = job
    bad = 0
    with ThreadPoolExecutor(READ_THREADS) as ex:
        futs = [ex.submit(_read, f"{_W['food']}/images/{iid}.jpg") for iid in ids]
        for k, fu in enumerate(futs):
            try:
                _W["arr"][start + k] = load_small(io.BytesIO(fu.result()))
            except Exception:
                bad += 1
    _W["arr"].flush()
    return len(ids), bad


def build_cache(name, ids, food):
    """Decode `ids` into a (N,176,176,3) uint8 memmap. Returns the memmap."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.u8"
    n = len(ids)
    np.memmap(path, np.uint8, "w+", shape=(n, STORE, STORE, 3)).flush()
    chunk = 500
    jobs = [(i, ids[i:i + chunk]) for i in range(0, n, chunk)]
    t0, done, bad = time.time(), 0, 0
    with Pool(os.cpu_count() or 4, _init_worker, (str(path), n, str(food))) as pool:
        for m, b in pool.imap_unordered(_fill, jobs):
            done += m; bad += b
            if done % 10000 < chunk:
                log(f"  cache {name}: {done}/{n} ({done / (time.time() - t0):.0f} img/s)")
    log(f"cache {name}: {n} images in {time.time() - t0:.0f}s, unreadable={bad}")
    return np.memmap(path, np.uint8, "r", shape=(n, STORE, STORE, 3))


# --------------------------------------------------------------- GPU side ---
class Batches:
    """Background-thread batch loader over a memmap shard (pinned memory)."""

    def __init__(self, arr, labels, idx, bs):
        self.arr, self.labels, self.idx, self.bs = arr, labels, idx, bs

    def __len__(self):
        return len(self.idx) // self.bs if self.bs else 0

    def __iter__(self):
        import queue, threading
        q = queue.Queue(maxsize=6)

        def work():
            for b in range(len(self)):
                sel = np.sort(self.idx[b * self.bs:(b + 1) * self.bs])
                x = torch.from_numpy(np.ascontiguousarray(self.arr[sel])).pin_memory()
                y = torch.from_numpy(self.labels[sel]).pin_memory()
                q.put((x, y))
            q.put(None)

        threading.Thread(target=work, daemon=True).start()
        while (item := q.get()) is not None:
            yield item


def to_input(x_u8, train):
    """uint8 NHWC on GPU -> normalized float NCHW 224x224 (channels_last)."""
    from torchvision.ops import roi_align
    x = x_u8.permute(0, 3, 1, 2).float()
    n, dev = x.shape[0], x.device
    if train:   # RandomResizedCrop(scale 0.35-1, ratio 3/4-4/3) + horizontal flip
        area = torch.empty(n, device=dev).uniform_(0.35, 1.0) * STORE * STORE
        logr = torch.empty(n, device=dev).uniform_(np.log(3 / 4), np.log(4 / 3))
        w = torch.sqrt(area * torch.exp(logr)).clamp(16, STORE)
        h = torch.sqrt(area / torch.exp(logr)).clamp(16, STORE)
        x0 = torch.rand(n, device=dev) * (STORE - w)
        y0 = torch.rand(n, device=dev) * (STORE - h)
        boxes = torch.stack([torch.arange(n, device=dev, dtype=torch.float), x0, y0, x0 + w, y0 + h], 1)
        x = roi_align(x, boxes, (IMG, IMG), 1.0, 2, True)
        flip = torch.rand(n, device=dev) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
    else:
        x = F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1) * 255
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def build_model(n_classes, ckpt=None):
    import torchvision
    if ckpt is None:
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    else:
        m = torchvision.models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        m.load_state_dict(ckpt["state_dict"])
    return m


@torch.no_grad()
def evaluate(model, arr, labels, rank, world, bs=256):
    model.eval()
    idx = np.arange(rank, len(labels), world)                 # every image exactly once
    loader = Batches(arr, labels, idx, bs)
    correct = torch.zeros(2, device="cuda")
    tail = idx[len(loader) * bs:]                              # leftover < bs images
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(to_input(x.cuda(non_blocking=True), False)).argmax(1)
        correct += torch.tensor([(p == y.cuda()).sum().item(), len(y)], device="cuda")
    if len(tail):
        sel = np.sort(tail)
        x = torch.from_numpy(np.ascontiguousarray(arr[sel])).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(to_input(x, False)).argmax(1).cpu()
        correct += torch.tensor([(p.numpy() == labels[sel]).sum(), len(sel)], device="cuda", dtype=torch.float)
    if world > 1:
        dist.all_reduce(correct)
    model.train()
    return (correct[0] / correct[1]).item()


def worker(rank, world, job):
    """One process per GPU. job: dict with paths/hyper-params (spawn start)."""
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(job["port"])
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.manual_seed(1000 + rank)
    torch.backends.cudnn.benchmark = True
    if rank == 0:
        log(f"worker: world={world} GPUs:",
            [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])

    tr_y, te_y = job["train_y"], job["test_y"]          # memmaps opened per process
    tr_x = np.memmap(job["train_x"], np.uint8, "r", shape=(len(tr_y), STORE, STORE, 3))
    te_x = np.memmap(job["test_x"], np.uint8, "r", shape=(len(te_y), STORE, STORE, 3))
    ckpt = torch.load(job["ckpt"], map_location="cpu", weights_only=False) if job["ckpt"] else None
    model = build_model(job["n_classes"], ckpt).cuda().to(memory_format=torch.channels_last)
    net = nn.parallel.DistributedDataParallel(model, device_ids=[rank]) if world > 1 else model

    hp = job["hp"]
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.SGD([{"params": decay, "weight_decay": 5e-5},
                           {"params": no_decay, "weight_decay": 0}],
                          lr=hp["lr"], momentum=0.9, nesterov=True)
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    per_rank = len(tr_y) // world
    steps = per_rank // BATCH_PER_GPU
    total, warm = steps * hp["epochs"], steps * hp["warmup"]

    def lr_at(s):
        if s < warm:
            return hp["lr"] * (0.1 + 0.9 * s / warm)
        return 0.5 * hp["lr"] * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm)))

    history, step = [], 0
    for ep in range(hp["epochs"]):
        perm = np.random.default_rng(SEED + ep).permutation(len(tr_y))
        mine = perm[rank * per_rank:(rank + 1) * per_rank]       # equal shard per GPU
        torch.cuda.synchronize(); dist.barrier() if world > 1 else None
        t0, seen, loss_sum = time.time(), 0, torch.zeros((), device="cuda")
        for x, y in Batches(tr_x, tr_y, mine, BATCH_PER_GPU):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            x = to_input(x.cuda(non_blocking=True), True)
            y = y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(net(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            loss_sum += loss.detach(); seen += len(y); step += 1
        torch.cuda.synchronize(); dist.barrier() if world > 1 else None
        ep_time = time.time() - t0
        rec = {"epoch": ep + 1, "epoch_seconds": round(ep_time, 1),
               "img_per_s": round(seen * world / ep_time, 1),
               "loss": round(loss_sum.item() / max(1, steps), 4)}
        if job.get("timing_only"):
            if rank == 0:
                log(f"timing epoch on {world} GPU(s): {ep_time:.1f}s ({rec['img_per_s']} img/s)")
                Path(job["result"]).write_text(json.dumps(rec))
            break
        last = ep + 1 == hp["epochs"]
        if last or (hp["eval_every"] and (ep + 1) % hp["eval_every"] == 0):
            rec["test_acc"] = round(evaluate(model, te_x, te_y, rank, world), 4)
        history.append(rec)
        if rank == 0:
            log("epoch", rec)

    if rank == 0 and not job.get("timing_only"):
        torch.save({"arch": "resnet50", "state_dict": model.state_dict(),
                    "classes": job["classes"], "store": STORE, "img": IMG,
                    "mean": MEAN, "std": STD}, OUT / "model.pt")
        Path(job["result"]).write_text(json.dumps({"history": history,
                                                   "accuracy": history[-1]["test_acc"]}))
    if world > 1:
        dist.barrier(); dist.destroy_process_group()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(world, job):
    """Start one fresh process per GPU. 'spawn', not 'fork': forking after the
    parent has used torch's CPU thread pool deadlocks the children."""
    job = dict(job, port=free_port())
    tmp.start_processes(worker, args=(world, job), nprocs=world, join=True, start_method="spawn")
    return json.loads(Path(job["result"]).read_text())


# -------------------------------------------------------------------- main ---
def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ngpu = gpu_count()
    log(f"GPU count: {ngpu}")
    log("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"),
        "| /dev/nvidia*:", sorted(p.name for p in Path("/dev").glob("nvidia[0-9]*")))
    if ngpu == 0:
        sys.exit("No GPU - enable the T4 x2 accelerator")
    if ngpu < 2:
        log("WARNING: only 1 GPU visible - expected T4 x2")

    food = find_food_root()
    log("Food-101 root:", food)
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    log(f"split: train={len(train_ids)} test={len(test_ids)}")
    assert len(train_ids) == 70700 and len(test_ids) == 20200, "split mismatch"

    others = [p for p in walk_files(INPUT) if food not in p.parents]
    ckpt_files = sorted(p for p in others if p.name == "model.pt")
    batch_files = sorted(p for p in others if p.name.startswith("batch_") and p.suffix == ".csv")
    ckpt = ckpt_files[0] if ckpt_files else None
    first = ckpt is None
    log("mode:", "FIRST RUN" if first else f"RETRAIN from {ckpt}")

    prev = {}
    if not first:
        mj = ckpt.parent / "metrics.json"
        prev = json.loads(mj.read_text()) if mj.exists() else {}

    batch_name, batch_rows = "none", []
    if first:
        hp = FIRST
        ids = train_ids
        labels = [cidx[i.split("/")[0]] for i in ids]
    else:
        hp = RETRAIN
        if batch_files:
            bf = batch_files[-1]
            batch_name = bf.stem
            with open(bf, newline="") as f:
                for r in csv.DictReader(f):
                    iid, lab = r["image_id"].strip(), r["label"].strip()
                    if iid and lab in cidx:
                        batch_rows.append((iid, cidx[lab]))   # class from the label column
            log(f"batch {bf.name}: {len(batch_rows)} rows")
        else:
            log("WARNING: no batch_*.csv found - retraining on replay images only")
        replay = random.Random(time.time_ns()).sample(train_ids, hp["replay"])
        ids = [r[0] for r in batch_rows] + replay
        labels = [r[1] for r in batch_rows] + [cidx[i.split("/")[0]] for i in replay]

    if SMOKE:   # small subset, 2 epochs: checks caching, DDP, eval, saving
        ids, labels, test_ids = ids[::35], labels[::35], test_ids[::20]
        hp = dict(hp, epochs=2)
        log(f"SMOKE TEST: train={len(ids)} test={len(test_ids)}")

    import shutil
    log("disk /tmp free GB:", round(shutil.disk_usage("/tmp").free / 1e9, 1))
    build_cache("train", ids, food)
    build_cache("test", test_ids, food)
    train_x, test_x = str(CACHE / "train.u8"), str(CACHE / "test.u8")
    train_y = np.array(labels, dtype=np.int64)
    test_y = np.array([cidx[i.split("/")[0]] for i in test_ids], dtype=np.int64)

    if first:   # download pretrained weights once, before starting workers
        build_model(len(classes))

    job = dict(train_x=train_x, train_y=train_y, test_x=test_x, test_y=test_y,
               n_classes=len(classes), classes=classes, hp=hp,
               ckpt=str(ckpt) if ckpt else None, result="/tmp/result.json")

    speed = {}
    if first and ngpu >= 2 and not os.environ.get("SKIP_TIMING"):
        log("=== timing: 1 epoch on 1 GPU ===")
        one = launch(1, dict(job, timing_only=True, hp=dict(hp, epochs=1)))
        speed = {"epoch_seconds_1gpu": one["epoch_seconds"], "img_per_s_1gpu": one["img_per_s"]}
        # choose 15-20 epochs so the whole first run lands near TARGET_MINUTES
        est_epoch = one["epoch_seconds"] / 1.8 * 1.12           # 2 GPUs + per-epoch test eval
        left = TARGET_MINUTES * 60 - (time.time() - t_start) - 90
        if not SMOKE:
            hp = dict(hp, epochs=int(max(15, min(20, left // est_epoch))))
        job["hp"] = hp
        log(f"estimated 2-GPU epoch ~{est_epoch:.0f}s -> training {hp['epochs']} epochs")

    log(f"=== training on {ngpu} GPU(s), {hp['epochs']} epochs, {len(train_y)} images ===")
    res = launch(ngpu, job)
    h = res["history"]
    if speed:
        speed["epoch_seconds_2gpu"] = h[0]["epoch_seconds"]
        speed["img_per_s_2gpu"] = h[0]["img_per_s"]
        speed["speedup"] = round(speed["epoch_seconds_1gpu"] / speed["epoch_seconds_2gpu"], 2)
        log("SPEEDUP", speed)

    run_minutes = round((time.time() - t_start) / 60, 1)
    metrics = {
        "accuracy": round(res["accuracy"], 4),
        "model_version": "initial" if first else f"retrain-{batch_name}",  # Jenkins sets build-N
        "trained_on_batch": batch_name,
        "gpus": ngpu if first else prev.get("gpus", ngpu),
        "train_minutes": run_minutes if first else prev.get("train_minutes", run_minutes),
        "student_id": STUDENT_ID,
        # extra info for the report (the app only returns the six fields above)
        "last_run_minutes": run_minutes,
        "last_run_mode": "first" if first else "retrain",
        "first_run_speedup": speed or prev.get("first_run_speedup", {}),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUT / "train_log.json").write_text(json.dumps({"history": h, "speed": speed}, indent=2))
    log("METRICS", json.dumps(metrics))
    shutil.rmtree(CACHE, ignore_errors=True)   # keep it out of the kernel output


if __name__ == "__main__":
    main()
