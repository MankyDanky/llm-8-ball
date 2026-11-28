FROM python:3.11-slim
WORKDIR /app
ENV NUMBA_CACHE_DIR=/opt/numba-cache NUMBA_CPU_NAME=generic PYTHONPATH=/app:/app/physics_v2
RUN mkdir -p /opt/numba-cache \
    && pip install --no-cache-dir --extra-index-url https://archive.panda3d.org/ \
       trajectory-sdk==0.11.3 pooltool-billiards==0.6.0
COPY . /app/
RUN python -c "from break_gate_v11.harness import new_game; from break_gate_v11.openings import verify_openings; from physics_v2.engine import simulate; print(len(verify_openings()), new_game(0, 'test').phase, simulate.__module__)"
