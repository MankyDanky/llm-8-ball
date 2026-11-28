FROM python:3.11-slim
WORKDIR /app
ENV NUMBA_CACHE_DIR=/opt/numba-cache NUMBA_CPU_NAME=generic PYTHONPATH=/app:/app/physics_v2
RUN mkdir -p /opt/numba-cache \
    && pip install --no-cache-dir --extra-index-url https://archive.panda3d.org/ \
       trajectory-sdk==0.11.3 pooltool-billiards==0.6.0
COPY . /app/
RUN python -c "from decision_game_break_gate_v13.harness import new_game; from decision_game_break_gate_v13.openings import verify_openings; from physics_v2.engine import simulate; from physics_v8.guard import validate_system_state; print(len(verify_openings()), new_game(0, 'test').phase, simulate.__module__, validate_system_state.__module__)"
