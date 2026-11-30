"""Pytest setup shared by the backend tests.

`main` turns Numba's JIT off before it imports Pooltool. The tests import
`session` first, which imports Pooltool with the JIT on, so the switch in
`main` then lands mid-process and leaves compiled kernels calling plain
Python ones ("Shot simulation unavailable"). Turn it off here, before any
test module is imported, so the tests run the same configuration as the
server. This file's location also puts this directory on `sys.path`.
"""

import os

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
