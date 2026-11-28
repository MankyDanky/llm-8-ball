FROM python:3.11-slim
WORKDIR /app
ENV NUMBA_CACHE_DIR=/opt/numba-cache NUMBA_CPU_NAME=generic PYTHONPATH=/app:/app/physics_v2
RUN mkdir -p /opt/numba-cache \
    && pip install --no-cache-dir --extra-index-url https://archive.panda3d.org/ \
       trajectory-sdk==0.11.3 pooltool-billiards==0.6.0
COPY . /app/
RUN python -c "from decision_v10.dataset import load_pilot_state; from decision_probe_v2_train.harness import collect_probe_dialogue; from decision_probe_v2_train.spec import build_spec; print(load_pilot_state(0, 'train')['scenario'], len(build_spec().tasks))"
