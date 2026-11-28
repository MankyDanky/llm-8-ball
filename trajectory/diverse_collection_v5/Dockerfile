FROM python:3.11-slim
WORKDIR /app
ENV NUMBA_CACHE_DIR=/opt/numba-cache NUMBA_CPU_NAME=generic PYTHONPATH=/app:/app/physics_v2
RUN mkdir -p /opt/numba-cache \
    && pip install --no-cache-dir --extra-index-url https://archive.panda3d.org/ \
       trajectory-sdk==0.11.3 pooltool-billiards==0.6.0
COPY . /app/
RUN python -c "from diverse_collection_v5.selection import source_references, selected_state; from diverse_collection_v5.harness import run; from diverse_collection_v5.spec import build_spec; ref=source_references('train')[0]; print(selected_state(ref['source'], ref['source_task_id'], 'train')['scenario'], len(build_spec().tasks))"
