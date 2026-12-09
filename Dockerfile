FROM python:3.12.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
WORKDIR /srv/propval
COPY requirements-api.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt \
    && groupadd --system propval && useradd --system --gid propval propval
COPY app app
COPY include/ml include/ml
COPY --chown=propval:propval artifacts/champion/model.joblib artifacts/champion/metrics.json artifacts/champion/
RUN chown propval:propval artifacts artifacts/champion
USER propval
EXPOSE 8000
CMD ["python", "-m", "app.main"]
