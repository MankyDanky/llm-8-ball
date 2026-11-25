FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir trajectory-sdk==0.11.3
COPY grader.py harness.py tasks.jsonl /app/
