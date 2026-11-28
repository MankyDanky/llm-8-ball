FROM python:3.11-slim
WORKDIR /app
ENV NUMBA_CACHE_DIR=/opt/numba-cache NUMBA_CPU_NAME=generic PYTHONPATH=/app:/app/physics_v2
RUN mkdir -p /opt/numba-cache \
    && pip install --no-cache-dir --extra-index-url https://archive.panda3d.org/ \
       trajectory-sdk==0.11.3 pooltool-billiards==0.6.0
COPY . /app/
RUN python -c "from diverse_collection_v4.selection import selected_state; from diverse_collection_v4.harness import run; from diverse_collection_v4.spec import build_spec; from prompt_v14 import observation; print(selected_state(1, 'train')['scenario'], len(build_spec().tasks))"
