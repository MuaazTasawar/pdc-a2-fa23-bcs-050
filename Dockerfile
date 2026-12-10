# Food-101 classifier service - FA23-BCS-050
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/app/model
WORKDIR /app

# CPU-only PyTorch keeps the image small enough for a 2-4 GB VM
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

COPY app/ app/
# model.pt + metrics.json come from the Kaggle run (kaggle kernels output -> model/)
COPY model/model.pt model/metrics.json model/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
