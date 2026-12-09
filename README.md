# PDC Assignment 2 — Food-101 multi-GPU training + Jenkins retraining

Roll: FA23-BCS-050 · Docker Hub: `fa23-bcs-050-food101`

## Layout
```
config/FA23-BCS-050.json   per-student split config
split.py                   instructor's split script (unchanged)
data/                      data batches (batch_XX.csv: image_id,label)
kaggle/                    train.py + kernel-metadata.json (Kaggle T4 x2)
app/                       FastAPI service (/accuracy, /predict)
Dockerfile
```

## Make the split
```
python split.py config/FA23-BCS-050.json <food-101 dir with meta/ and images/> .
```
Expected output: `train=70700 test=20200`.
