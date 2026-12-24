"""One BLAS thread while the package divides its work among threads of its own.

The number of BLAS threads belongs to the whole process, not to a thread. If two solvers in two Python
threads set and reset it independently, the second one takes the 1 of the first for the original value, and
BLAS stays at one thread for good. Hence the counter: the first user sets the limit, the last one takes it
back.
"""

import contextlib
import threading

from threadpoolctl import ThreadpoolController

_lock = threading.Lock()
_controller = None  # finding the BLAS libraries takes some milliseconds, so it is done once
_limit = None
_users = 0


@contextlib.contextmanager
def one_blas_thread():
    """Context in which every BLAS call runs on the thread that made it."""
    global _controller, _limit, _users
    with _lock:
        if not _users:
            _controller = _controller or ThreadpoolController()
            _limit = _controller.limit(limits=1, user_api="blas")
        _users += 1
    try:
        yield
    finally:
        with _lock:
            _users -= 1
            if not _users:
                _limit.restore_original_limits()
