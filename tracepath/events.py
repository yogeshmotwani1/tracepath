"""Runbook update events and the log they travel on.

The ingestion service publishes a versioned RunbookEvent for every runbook change, keyed
by runbook id so updates to one runbook stay in order. The search service consumes the
topic, applies an event only if its version is newer than what it has indexed (stale or
duplicate deliveries are ignored), and commits its offset after applying. On restart the
search service replays the topic from the beginning to rebuild its index.

Two interchangeable buses:
  RedisStreamBus  Redis Streams with consumer groups (the services, docker-compose)
  FileLogBus      an append-only, offset-addressed log on disk with the same semantics
                  (tests and the in-browser demo, where no server is available)
"""
import json
import os
import socket
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field

TOPIC = "runbook-updates"

try:  # not available in every runtime (for example Pyodide)
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None


def _flock(f, lock):
    """Cross-process lock where the platform supports it."""
    if fcntl is None:
        return False
    try:
        fcntl.flock(f, fcntl.LOCK_EX if lock else fcntl.LOCK_UN)
        return True
    except OSError:
        return False


@dataclass
class RunbookEvent:
    runbook_id: str
    version: int
    title: str
    use_when: str
    steps: list
    updated_at: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class Record:
    offset: int
    key: str
    value: dict


# ---- file-backed log ---------------------------------------------------------------
class FileLogBus:
    def __init__(self, root):
        self.root = root
        os.makedirs(os.path.join(root, "offsets"), exist_ok=True)
        self._lock = threading.Lock()

    def _topic_path(self, topic):
        return os.path.join(self.root, f"{topic}.log")

    def publish(self, topic, key, value):
        path = self._topic_path(topic)
        with self._lock, open(path, "a+", encoding="utf-8") as f:
            locked = _flock(f, True)
            try:
                f.seek(0)
                offset = sum(1 for _ in f)
                f.write(json.dumps({"offset": offset, "key": key, "value": value}) + "\n")
                f.flush()
            finally:
                if locked:
                    _flock(f, False)
        return offset

    def read(self, topic, start, max_records):
        path = self._topic_path(topic)
        if not os.path.exists(path):
            return []
        out = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i < start:
                    continue
                if len(out) >= max_records:
                    break
                rec = json.loads(line)
                out.append(Record(rec["offset"], rec["key"], rec["value"]))
        return out

    def end_offset(self, topic):
        path = self._topic_path(topic)
        if not os.path.exists(path):
            return 0
        with open(path, encoding="utf-8") as f:
            return sum(1 for _ in f)

    def consumer(self, topic, group):
        return FileLogConsumer(self, topic, group)


class FileLogConsumer:
    def __init__(self, bus, topic, group):
        self.bus, self.topic, self.group = bus, topic, group
        self._offset_path = os.path.join(bus.root, "offsets", f"{group}--{topic}.json")
        self.position = self.committed()

    def committed(self):
        try:
            with open(self._offset_path, encoding="utf-8") as f:
                return json.load(f)["offset"]
        except (FileNotFoundError, ValueError, KeyError):
            return 0

    def poll(self, max_records=100):
        records = self.bus.read(self.topic, self.position, max_records)
        if records:
            self.position = records[-1].offset + 1
        return records

    def commit(self):
        tmp = self._offset_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"offset": self.position}, f)
        os.replace(tmp, self._offset_path)

    def seek_to_beginning(self):
        self.position = 0

    def lag(self):
        return self.bus.end_offset(self.topic) - self.position


# ---- Redis Streams -------------------------------------------------------------------
class RedisStreamBus:
    """XADD publishes; each service reads through its own consumer group with XREADGROUP
    and acknowledges with XACK after applying; a replay reads the whole stream with XRANGE."""

    def __init__(self, url="redis://localhost:6379/0"):
        from .redis_client import RedisClient
        self.url = url
        self.client = RedisClient(url)

    def publish(self, topic, key, value):
        return self.client.execute("XADD", topic, "*", "key", key, "value", json.dumps(value))

    def read(self, topic, start, max_records):
        rows = self.client.execute("XRANGE", topic, "-" if start in (0, None) else f"({start}",
                                   "+", "COUNT", max_records)
        return [_record(r) for r in rows or []]

    def consumer(self, topic, group):
        return RedisStreamConsumer(self.url, topic, group)


def _record(row):
    entry_id, fields = row
    f = dict(zip(fields[::2], fields[1::2]))
    return Record(entry_id, f.get("key"), json.loads(f["value"]))


class RedisStreamConsumer:
    def __init__(self, url, topic, group, name=None):
        from .redis_client import RedisClient, RedisError
        self.client = RedisClient(url)  # its own connection
        self.topic, self.group = topic, group
        # A stable name lets a restarted service pick up its own unacknowledged entries.
        self.name = name or os.environ.get("TRACEPATH_CONSUMER") or socket.gethostname()
        try:
            self.client.execute("XGROUP", "CREATE", topic, group, "0", "MKSTREAM")
        except RedisError as e:
            if "BUSYGROUP" not in str(e):
                raise
        self._unacked = []
        self._replay_after = None  # stream id while replaying with XRANGE
        self.position = None

    def poll(self, max_records=100):
        if self._replay_after is not None:
            rows = self.client.execute("XRANGE", self.topic,
                                       "-" if self._replay_after == "-" else f"({self._replay_after}",
                                       "+", "COUNT", max_records)
            if rows:
                records = [_record(r) for r in rows]
                self._replay_after = self.position = records[-1].offset
                return records
            self._replay_after = None
            # Entries this consumer read before a restart but never acknowledged were just
            # replayed, so acknowledge them now.
            pending = self.client.execute("XREADGROUP", "GROUP", self.group, self.name,
                                          "STREAMS", self.topic, "0")
            ids = [row[0] for _, rows in pending or [] for row in rows]
            if ids:
                self.client.execute("XACK", self.topic, self.group, *ids)
        reply = self.client.execute("XREADGROUP", "GROUP", self.group, self.name, "COUNT", max_records,
                                    "STREAMS", self.topic, ">")
        records = [_record(row) for _, rows in reply or [] for row in rows]
        if records:
            self._unacked.extend(r.offset for r in records)
            self.position = records[-1].offset
        return records

    def commit(self):
        if self._unacked:
            self.client.execute("XACK", self.topic, self.group, *self._unacked)
            self._unacked = []

    def seek_to_beginning(self):
        self._replay_after = "-"

    def committed(self):
        for info in self.client.execute("XINFO", "GROUPS", self.topic) or []:
            d = dict(zip(info[::2], info[1::2]))
            if d.get("name") == self.group:
                return d.get("last-delivered-id")
        return None

    def lag(self):
        return 0 if self._replay_after is None else 1


def make_bus():
    if os.environ.get("TRACEPATH_BUS", "file") == "redis":
        return RedisStreamBus(os.environ.get("TRACEPATH_REDIS", "redis://localhost:6379/0"))
    return FileLogBus(os.environ.get("TRACEPATH_LOG_DIR", "var/events"))


# ---- consumer side: keep the search index in step with the log --------------------
class RunbookIndexer:
    def __init__(self, assistant, bus, group="search-service"):
        self.assistant = assistant
        self.consumer = bus.consumer(TOPIC, group)
        self.stats = {"applied": 0, "stale_ignored": 0, "replays": 0}

    def apply(self, event):
        graph = self.assistant.graph
        current = graph.node(event.runbook_id)
        current_version = current.get("version", 1) if current else 0
        if event.version <= current_version:
            self.stats["stale_ignored"] += 1
            return False
        runbook = {"id": event.runbook_id, "title": event.title, "use_when": event.use_when,
                   "steps": list(event.steps), "version": event.version}
        graph.update_runbook(runbook)
        self.assistant.retriever.reindex_runbook(runbook)
        self.assistant.cache.clear()
        self.stats["applied"] += 1
        return True

    def poll_once(self, max_records=100):
        records = self.consumer.poll(max_records)
        for rec in records:
            self.apply(RunbookEvent.from_dict(rec.value))
        if records:
            self.consumer.commit()
        return len(records)

    def replay(self):
        """Rebuild from the start of the log, as the search service does on startup."""
        self.consumer.seek_to_beginning()
        self.stats["replays"] += 1
        total, idle = 0, 0
        while True:
            n = self.poll_once()
            total += n
            if n == 0:
                if self.consumer.lag() <= 0 or idle >= 20:
                    return total
                idle += 1
