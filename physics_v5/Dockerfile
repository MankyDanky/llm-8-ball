FROM python:3.11-slim
WORKDIR /app
ENV NUMBA_CACHE_DIR=/opt/numba-cache NUMBA_CPU_NAME=generic PYTHONPATH=/app:/app/physics_v2
RUN mkdir -p /opt/numba-cache \
    && pip install --no-cache-dir --extra-index-url https://archive.panda3d.org/ \
       trajectory-sdk==0.11.3 pooltool-billiards==0.6.0
COPY . /app/
RUN python -c "from physics_v4.tasks import load_task; from physics_v5.prompt import render_prompt; t=load_task(0,'test'); print(render_prompt(t)[:80])"
