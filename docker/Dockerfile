FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY serving ./serving
COPY benchmark ./benchmark
COPY artifacts/registry/empty.json ./artifacts/registry/
RUN mkdir /events && chown 10001:10001 /events
USER 10001:10001
EXPOSE 8080
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8080"]
