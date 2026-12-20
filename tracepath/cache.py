"""A thread-safe, single-flight answer cache.

When many requests ask the same thing at the same moment, only the first one computes the
answer (the LLM call); the others wait for that result instead of making their own call.
Finished results are kept for a TTL in a small LRU. Errors are shared with waiting callers
but never cached.
"""
import threading
import time
from collections import OrderedDict


class _Flight:
    __slots__ = ("done", "value", "error")

    def __init__(self):
        self.done = threading.Event()
        self.value = None
        self.error = None


class SingleFlightCache:
    def __init__(self, maxsize=1024, ttl=300.0, clock=time.monotonic):
        self.maxsize, self.ttl, self.clock = maxsize, ttl, clock
        self._lock = threading.Lock()
        self._items = OrderedDict()   # key -> (expires_at, value)
        self._inflight = {}           # key -> _Flight
        self.stats = {"hits": 0, "misses": 0, "coalesced": 0, "computed": 0}

    def get_or_compute(self, key, compute):
        """Return (value, how) where how is 'hit', 'coalesced' or 'computed'."""
        with self._lock:
            item = self._items.get(key)
            if item and item[0] > self.clock():
                self._items.move_to_end(key)
                self.stats["hits"] += 1
                return item[1], "hit"
            flight = self._inflight.get(key)
            if flight is not None:
                self.stats["coalesced"] += 1
                leader = False
            else:
                flight = self._inflight[key] = _Flight()
                self.stats["misses"] += 1
                leader = True

        if not leader:
            flight.done.wait()
            if flight.error is not None:
                raise flight.error
            return flight.value, "coalesced"

        try:
            flight.value = compute()
            with self._lock:
                self.stats["computed"] += 1
                self._items[key] = (self.clock() + self.ttl, flight.value)
                self._items.move_to_end(key)
                while len(self._items) > self.maxsize:
                    self._items.popitem(last=False)
            return flight.value, "computed"
        except BaseException as exc:
            flight.error = exc
            raise
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            flight.done.set()

    def clear(self):
        with self._lock:
            self._items.clear()
