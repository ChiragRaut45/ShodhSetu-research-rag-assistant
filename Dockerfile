
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    HF_HOME=/home/user/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -u 1000 user

# Upgrade Python installation tools
RUN python -m pip install --upgrade pip setuptools wheel

# Install CPU-only PyTorch
RUN pip install --no-cache-dir \
    --only-binary=:all: \
    torch==2.7.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple

# Install remaining Python dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY --chown=user:user . .

# Configure directory permissions
RUN mkdir -p /home/user/.cache/huggingface \
    && chown -R user:user /app /home/user

# Switch to non-root user
USER user

# Application port
EXPOSE 7860

# Start Flask using Gunicorn
CMD ["gunicorn", \
     "--bind", "0.0.0.0:7860", \
     "--workers", "1", \
     "--threads", "4", \
     "--timeout", "600", \
     "app:app"]
