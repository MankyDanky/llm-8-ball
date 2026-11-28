FROM python:3.11-slim
WORKDIR /app
ENV NUMBA_CACHE_DIR=/opt/numba-cache NUMBA_CPU_NAME=generic PYTHONPATH=/app:/app/physics_v2
RUN mkdir -p /opt/numba-cache \
    && pip install --no-cache-dir --extra-index-url https://archive.panda3d.org/ \
       trajectory-sdk==0.11.3 pooltool-billiards==0.6.0
COPY . /app/
RUN python -c "from hybrid_live_protocol_gate_v17.harness import play_game; from hybrid_live_protocol_gate_v17.openings import verify_openings; print(len(verify_openings('dev')) if __import__('pathlib').Path('/app/hybrid_live_protocol_gate_v17/openings_dev.jsonl').exists() else len(verify_openings('confirm')))"
