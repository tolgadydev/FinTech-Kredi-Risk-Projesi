FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY services/api/requirements.txt services/api/requirements.txt
RUN pip install --no-cache-dir -r services/api/requirements.txt
COPY packages/credit_decision packages/credit_decision
RUN pip install --no-cache-dir ./packages/credit_decision
COPY config config
COPY services/api services/api

WORKDIR /app/services/api
RUN python manage.py collectstatic --noinput
RUN useradd --create-home app
USER app
CMD ["gunicorn", "core.wsgi", "--bind", "0.0.0.0:8000", "--workers", "2"]
