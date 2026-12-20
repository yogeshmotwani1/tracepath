"""A small Redis client speaking RESP2 over a socket, with no dependencies.

Enough for Redis Streams (XADD, XRANGE, XGROUP, XREADGROUP, XACK) and a few basics.
Production code could use redis-py instead; this keeps the package dependency-free.
"""
import socket
import threading
from urllib.parse import urlparse


class RedisError(Exception):
    pass


class RedisClient:
    def __init__(self, url="redis://localhost:6379/0", timeout=10.0):
        u = urlparse(url)
        self.host, self.port = u.hostname or "localhost", u.port or 6379
        self.db = int((u.path or "/0").lstrip("/") or 0)
        self.password = u.password
        self.timeout = timeout
        self._sock = None
        self._buf = b""
        self._lock = threading.Lock()

    # ---- connection ------------------------------------------------------------------
    def _connect(self):
        self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self._buf = b""
        if self.password:
            self._roundtrip(("AUTH", self.password))
        if self.db:
            self._roundtrip(("SELECT", self.db))

    def close(self):
        if self._sock:
            try:
                self._sock.close()
            finally:
                self._sock = None

    # ---- protocol --------------------------------------------------------------------
    @staticmethod
    def _encode(args):
        out = [b"*%d\r\n" % len(args)]
        for a in args:
            b = a if isinstance(a, bytes) else str(a).encode()
            out.append(b"$%d\r\n%s\r\n" % (len(b), b))
        return b"".join(out)

    def _readline(self):
        while b"\r\n" not in self._buf:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise ConnectionError("Redis closed the connection")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\r\n", 1)
        return line

    def _readexact(self, n):
        while len(self._buf) < n + 2:
            chunk = self._sock.recv(max(65536, n + 2 - len(self._buf)))
            if not chunk:
                raise ConnectionError("Redis closed the connection")
            self._buf += chunk
        data, self._buf = self._buf[:n], self._buf[n + 2:]
        return data

    def _read(self):
        line = self._readline()
        kind, rest = line[:1], line[1:]
        if kind == b"+":
            return rest.decode()
        if kind == b"-":
            raise RedisError(rest.decode())
        if kind == b":":
            return int(rest)
        if kind == b"$":
            n = int(rest)
            return None if n < 0 else self._readexact(n).decode()
        if kind == b"*":
            n = int(rest)
            return None if n < 0 else [self._read() for _ in range(n)]
        raise RedisError(f"unexpected reply {line[:20]!r}")

    def _roundtrip(self, args):
        self._sock.sendall(self._encode(args))
        return self._read()

    def execute(self, *args, timeout=None):
        """Send one command and return its parsed reply. Reconnects once on a dropped link."""
        with self._lock:
            for attempt in (1, 2):
                try:
                    if self._sock is None:
                        self._connect()
                    self._sock.settimeout(timeout if timeout is not None else self.timeout)
                    return self._roundtrip(args)
                except (ConnectionError, OSError):
                    self.close()
                    if attempt == 2:
                        raise
