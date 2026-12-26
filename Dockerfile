FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY datasets/ ./datasets/
COPY src/ ./src/
RUN pip install --no-cache-dir ".[dashboard]"

EXPOSE 8082
CMD ["traceeval", "serve", "--host", "0.0.0.0", "--port", "8082"]
