"""V8-only staged compatibility shim for all existing game imports."""
from physics_v2._v8_original_engine import *  # noqa: F401,F403
from physics_v8.guard import score, simulate
