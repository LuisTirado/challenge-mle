# syntax=docker/dockerfile:1.2
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
COPY requirements-test.txt .
COPY requirements-dev.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "challenge.api:app", "--host", "0.0.0.0", "--port", "8000"]