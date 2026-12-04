FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    HF_HUB_OFFLINE=1

WORKDIR /app

COPY worker/requirements.txt ./ml/worker/requirements.txt
RUN python -m pip install --no-cache-dir \
      --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu' \
    && python -m pip install --no-cache-dir \
      -r ml/worker/requirements.txt numpy==2.2.3 transformers==5.0.0 safetensors==0.5.3 \
    && python -m pip install --no-cache-dir --no-deps natasha==1.6.0

RUN groupadd --gid 10001 svodka \
    && useradd --uid 10001 --gid 10001 --create-home svodka

COPY worker/*.py ./ml/worker/
COPY embeddings/*.py ./ml/embeddings/
COPY quality/*.py ./ml/quality/
COPY topics/*.py ./ml/topics/
COPY topics/data/registry.json ./ml/topics/data/registry.json
COPY stories/*.py ./ml/stories/
COPY contradictions/*.py ./ml/contradictions/

USER svodka
STOPSIGNAL SIGINT
ENTRYPOINT ["python", "-m", "ml.worker"]
