FROM python:3.11-slim
WORKDIR /app
ENV NUMBA_CACHE_DIR=/opt/numba-cache NUMBA_CPU_NAME=generic PYTHONPATH=/app
RUN mkdir -p /opt/numba-cache \
    && pip install --no-cache-dir --extra-index-url https://archive.panda3d.org/ \
       trajectory-sdk==0.11.3 pooltool-billiards==0.6.0
COPY . /app/
RUN python -c "from physics_v3.tasks import load_task; from physics_v3.prompt import render_prompt; from physics_v3.harness import evaluate_response; t=load_task(0,'train','/app/physics_v3/tasks.jsonl'); print(render_prompt(t)[:80])"
