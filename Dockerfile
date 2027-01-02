FROM python:3.12-slim

WORKDIR /app

# CPU PyTorch first to avoid multi-GB CUDA wheels
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY api/ api/
COPY data/ data/
COPY evaluation/ evaluation/
COPY scoring/ scoring/
COPY speaking/ speaking/
COPY writing/ writing/

RUN pip install --no-cache-dir .

# Mount or copy checkpoints/writing_t5/best, checkpoints/writing_baselines,
# checkpoints/writing_calibration, and checkpoints/pretrained/granite-embedding-small
EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
