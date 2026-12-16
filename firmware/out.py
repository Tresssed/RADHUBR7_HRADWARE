"""Line-atomic JSON console output shared by main and worker threads.

Two threads printing interleaves partial lines on the UART; every JSON log
goes through one lock so each line stays parseable.
"""

import json
import _thread

_lock = _thread.allocate_lock()


def emit(obj):
    s = json.dumps(obj)
    _lock.acquire()
    try:
        print(s)
    finally:
        _lock.release()
