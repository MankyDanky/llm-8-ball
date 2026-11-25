FROM python:3.11-slim
WORKDIR /app
ENV NUMBA_CACHE_DIR=/opt/numba-cache NUMBA_CPU_NAME=generic
RUN mkdir -p /opt/numba-cache \
    && pip install --no-cache-dir --extra-index-url https://archive.panda3d.org/ \
       trajectory-sdk==0.11.3 pooltool-billiards==0.6.0
COPY engine.py harness.py tasks.jsonl /app/
# Build JIT kernels into the image, so each cloud rollout can reuse them.
RUN python -c "from engine import Action,load_task,score; score(load_task(0),Action(90,0.4,0,0,0,0.5,0.3))"
