FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SIM_DATA=/srv/snapshot
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py config.toml index.html ./
COPY --chown=65532:65532 snapshot/ snapshot/
USER 65532:65532
CMD ["python","serve.py"]
