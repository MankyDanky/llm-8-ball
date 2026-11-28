FROM python:3.11-slim
WORKDIR /app
ENV NUMBA_CACHE_DIR=/opt/numba-cache NUMBA_CPU_NAME=generic PYTHONPATH=/app:/app/physics_v2
RUN mkdir -p /opt/numba-cache \
    && pip install --no-cache-dir --extra-index-url https://archive.panda3d.org/ \
       trajectory-sdk==0.11.3 pooltool-billiards==0.6.0
COPY . /app/
RUN python -c "from decision_probe_game_gate_v14.openings import verify_openings; from decision_probe_game_gate_v14.spec import build_spec; from decision_probe_game_gate_v14.harness import probe_snapshot; print(len(verify_openings()), len(build_spec('dev').tasks), len(build_spec('confirm').tasks))"
