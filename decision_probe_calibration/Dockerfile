FROM python:3.11-slim
WORKDIR /app
ENV NUMBA_CACHE_DIR=/opt/numba-cache NUMBA_CPU_NAME=generic PYTHONPATH=/app:/app/physics_v2
RUN mkdir -p /opt/numba-cache \
    && pip install --no-cache-dir --extra-index-url https://archive.panda3d.org/ \
       trajectory-sdk==0.11.3 pooltool-billiards==0.6.0
COPY . /app/
RUN python -c "from decision_v10.dataset import load_pilot_state; from decision_probe_calibration.spec import build_spec; from decision_probe_calibration.harness import run; from physics_v2.engine import simulate; assert simulate.__module__ == 'physics_v8.guard'; print(load_pilot_state(0, 'test')['scenario'], len(build_spec().tasks))"
