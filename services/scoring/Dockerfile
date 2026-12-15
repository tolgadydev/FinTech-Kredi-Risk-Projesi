FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# Klasör yapısı depodakiyle aynı, çünkü kod models/ ve config/ yollarını buna göre buluyor.
WORKDIR /app
COPY services/scoring/requirements.txt services/scoring/requirements.txt
RUN pip install --no-cache-dir -r services/scoring/requirements.txt
COPY packages/credit_features packages/credit_features
RUN pip install --no-cache-dir ./packages/credit_features
COPY config config
COPY services/scoring services/scoring

RUN useradd --create-home app
USER app
WORKDIR /app/services/scoring
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
