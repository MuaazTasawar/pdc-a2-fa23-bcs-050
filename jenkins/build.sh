#!/usr/bin/env bash
# Jenkins "Execute shell" build step - FA23-BCS-050
# Retrain on Kaggle (T4 x2) when a new data batch is pushed, then deploy only
# if the new model beats the one the running app reports.
#
# Credentials (bound by Jenkins "Use secret text(s) or file(s)"):
#   KAGGLE_API_TOKEN            secret text  (Kaggle API token)
#   DOCKERHUB_USER/DOCKERHUB_TOKEN  username + password (Docker Hub PAT)
set -euo pipefail

KAGGLE_USER="muaaztasawar"
KERNEL="$KAGGLE_USER/fa23-bcs-050-food101-train"
BATCH_DS="$KAGGLE_USER/fa23-bcs-050-batches"
CKPT_DS="$KAGGLE_USER/fa23-bcs-050-checkpoint"
IMAGE="muaaztasawar/fa23-bcs-050-food101"
CONTAINER="food101"
APP_PORT=8000
APP_URL="${APP_URL:-http://localhost:$APP_PORT}"
KERNEL_TIMEOUT=$((40 * 60))
export PATH="/opt/kaggle/bin:$PATH"
export KAGGLE_API_TOKEN

WORK="$WORKSPACE/.build"
rm -rf "$WORK" && mkdir -p "$WORK"
ts() { date +%H:%M:%S; }
# run a kaggle command without its progress bars in the console log
quiet() {
  local rc=0
  "$@" > "$WORK/quiet.log" 2>&1 || rc=$?
  tr '\r' '\n' < "$WORK/quiet.log" | grep -v '%|' | grep -v '^[[:space:]]*$' || true
  return $rc
}

wait_dataset_ready() {   # $1 = dataset ref
  for i in $(seq 1 60); do
    s=$(kaggle datasets status "$1" 2>&1 || true)
    echo "[$(ts)] dataset $1 status: $s"
    [ "$s" = "ready" ] && return 0
    sleep 10
  done
  echo "dataset $1 did not become ready in 10 minutes"; return 1
}

# ---------------------------------------------------------------------------
# (1) Find the batch file that the latest commit added or changed
# ---------------------------------------------------------------------------
echo "=== (1) new data batch? ==="
git log -1 --format='commit %h by %an: %s'
BATCH=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '^data/batch_[^/]+\.csv$' | tail -n 1 || true)
if [ -z "$BATCH" ]; then
  echo "No batch file added or changed under data/ in the latest commit - nothing to do."
  exit 0
fi
BATCH_NAME=$(basename "$BATCH" .csv)
echo "Batch: $BATCH ($(($(wc -l < "$BATCH") - 1)) rows)"

mkdir -p "$WORK/batch"
cp datasets/batches/dataset-metadata.json "$WORK/batch/"
cp "$BATCH" "$WORK/batch/"
quiet kaggle datasets version -p "$WORK/batch" -m "$BATCH_NAME (Jenkins build $BUILD_NUMBER)"
wait_dataset_ready "$BATCH_DS"

# ---------------------------------------------------------------------------
# (2) Start the retraining on Kaggle, GPU T4 x2
# ---------------------------------------------------------------------------
echo "=== (2) kaggle kernels push (T4 x2) ==="
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

# ---------------------------------------------------------------------------
# (3) Poll until the run finishes (40-minute timeout, fail on error)
# ---------------------------------------------------------------------------
echo "=== (3) waiting for the Kaggle run ==="
start=$(date +%s); seen_running=0
while true; do
  s=$(kaggle kernels status "$KERNEL" 2>&1 || true)
  elapsed=$(( $(date +%s) - start ))
  echo "[$(ts)] +${elapsed}s $s"
  case "$s" in
    *[Qq][Uu][Ee][Uu][Ee]*|*[Rr][Uu][Nn][Nn][Ii][Nn][Gg]*) seen_running=1 ;;
    *[Cc][Oo][Mm][Pp][Ll][Ee][Tt][Ee]*)
      # right after the push the status can still show the PREVIOUS version
      [ "$seen_running" = 1 ] && break ;;
    *[Ee][Rr][Rr][Oo][Rr]*|*[Cc][Aa][Nn][Cc][Ee][Ll]*)
      [ "$seen_running" = 1 ] && { echo "Kaggle run failed: $s"; exit 1; } ;;
  esac
  if [ "$elapsed" -ge "$KERNEL_TIMEOUT" ]; then
    echo "Kaggle run did not finish within 40 minutes"; exit 1
  fi
  sleep 30
done

# ---------------------------------------------------------------------------
# (4) Download model.pt and metrics.json
# ---------------------------------------------------------------------------
echo "=== (4) kaggle kernels output ==="
mkdir -p "$WORK/out"
quiet kaggle kernels output "$KERNEL" -p "$WORK/out"
test -s "$WORK/out/model.pt" && test -s "$WORK/out/metrics.json"
echo "--- Kaggle run log (key lines)"
jq -r '.[].data' "$WORK/out/"*.log 2>/dev/null | grep -E "GPU count|device:|mode:|batch |cache |epoch \{|METRICS" | sed 's/^/  kaggle| /' || true
RUN_BATCH=$(jq -r .trained_on_batch "$WORK/out/metrics.json")
if [ "$RUN_BATCH" != "$BATCH_NAME" ]; then
  echo "metrics.json is for '$RUN_BATCH', expected '$BATCH_NAME' - stale output"; exit 1
fi
NEW=$(jq -r .accuracy "$WORK/out/metrics.json")

# ---------------------------------------------------------------------------
# Gate: deploy only if the new model is better than the running app
# ---------------------------------------------------------------------------
echo "=== gate ==="
OLD=$(curl -sf --max-time 15 "$APP_URL/accuracy" | jq -r .accuracy 2>/dev/null || true)
case "$OLD" in ''|null) echo "App not reachable - treating current accuracy as 0"; OLD=0 ;; esac
echo "new accuracy = $NEW   running app accuracy = $OLD"

if ! awk -v n="$NEW" -v o="$OLD" 'BEGIN { exit !(n > o) }'; then
  echo "model rejected"
  exit 0
fi

VERSION="build-$BUILD_NUMBER"
mkdir -p model
jq --arg v "$VERSION" '.model_version = $v' "$WORK/out/metrics.json" > model/metrics.json
cp "$WORK/out/model.pt" model/model.pt
echo "metrics: $(jq -c '{accuracy,model_version,trained_on_batch,gpus,train_minutes,student_id}' model/metrics.json)"

echo "--- upload model.pt as a new checkpoint version"
mkdir -p "$WORK/ckpt"
cp datasets/checkpoint/dataset-metadata.json model/model.pt model/metrics.json "$WORK/ckpt/"
quiet kaggle datasets version -p "$WORK/ckpt" -m "$VERSION acc=$NEW ($BATCH_NAME)"
wait_dataset_ready "$CKPT_DS"

echo "--- docker build + push :latest and :$VERSION"
docker build -q -t "$IMAGE:latest" -t "$IMAGE:$VERSION" .
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker push -q "$IMAGE:$VERSION"
docker push -q "$IMAGE:latest"
docker logout >/dev/null

echo "--- replace the running container"
docker rm -f "$CONTAINER" 2>/dev/null || true
docker run -d --name "$CONTAINER" --restart always -p "$APP_PORT:8000" "$IMAGE:$VERSION"
for i in $(seq 1 40); do
  curl -sf --max-time 5 "$APP_URL/health" >/dev/null && break
  sleep 3
done
echo "app now reports: $(curl -s "$APP_URL/accuracy")"
docker image prune -f >/dev/null || true
echo "model deployed"
