"""Line-atomic JSON console output shared by main and worker threads.

Two threads printing interleaves partial lines on the UART; every JSON log
goes through one lock so each line stays parseable.
"""

import json
import _thread

_lock = _thread.allocate_lock()
_seq = 0


def emit(obj):
    global _seq
    s = json.dumps(obj)
    _lock.acquire()
    try:
        _seq += 1
        if len(s) > 2 and s[0] == "{":
            print('{"seq":%d,%s' % (_seq, s[1:]))
        else:
            print(s)
    finally:
        _lock.release()
