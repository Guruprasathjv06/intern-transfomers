FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    HOST=0.0.0.0

WORKDIR /app

# Install CPU-only PyTorch wheels first to keep image size small (no CUDA binaries).
RUN pip install --no-cache-dir \
    torch==2.15.0 \
    torchvision==0.29.2 \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-cache DistilBERT tokenizer & weights inside the image so cold starts are fast.
RUN python -c "from transformers import AutoTokenizer, AutoModelForMaskedLM; \
    AutoTokenizer.from_pretrained('distilbert/distilbert-base-uncased'); \
    AutoModelForMaskedLM.from_pretrained('distilbert/distilbert-base-uncased', attn_implementation='eager', use_kernels=False)"

COPY app.py .
COPY explorer ./explorer
COPY static ./static

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
