FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    AUTO_BOOTSTRAP_INDEX=1

# Minimal shared libraries required by OpenCV / RapidOCR headless runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app

COPY --chown=user:user requirements.txt .

# Install CPU-only PyTorch first to avoid multi-GB CUDA wheels
RUN pip install --user --upgrade pip && \
    pip install --user --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 && \
    pip install --user -r requirements.txt

COPY --chown=user:user . .

RUN mkdir -p data artifacts chroma_db index reports

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
