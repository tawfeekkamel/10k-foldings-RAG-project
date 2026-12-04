FROM python:3.11-slim

# Prevent .pyc files, flush logs immediately, and keep pip cache out of image layers
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Minimal OS libraries needed by Docling/PyPdfium2, OpenMP, and container healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency manifest first so Docker caches this heavy layer across code edits
COPY requirements.txt .

# Install CPU-only PyTorch + torchvision together (~200MB) so docling reuses them instead of pulling ~2.5GB CUDA wheels
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Copy only the backend package source files
COPY backend/ ./backend/

EXPOSE 8000

# Bind 0.0.0.0 so requests from outside the container (host browser / frontend) can reach Uvicorn
CMD ["uvicorn", "backend.server:app", "--host", "0.0.0.0", "--port", "8000"]
