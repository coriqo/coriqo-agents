"""Per source and stream sync state, kept on the runner's disk.

Stores the INNER state object (the STATE line's `state` member), one small file
per source and stream, written atomically with mode 0600 in a 0700 directory.
A missing, unreadable or corrupt file means "start fresh": the sync reads
everything again and the receiving side dedupes on the primary key. It never
raises.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from .messages import State

_FORMAT = 1


def _key(source: str, namespace: Optional[str], stream: Optional[str]) -> str:
    return json.dumps([source, namespace, stream])


class StateStore:
    def __init__(self, directory: str | os.PathLike[str]):
        self.dir = Path(directory)

    def _path(self, source: str, namespace: Optional[str], stream: Optional[str]) -> Path:
        digest = hashlib.sha256(_key(source, namespace, stream).encode("utf-8")).hexdigest()[:40]
        return self.dir / f"{digest}.json"

    def save(self, source: str, state: State) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)
        payload = {
            "format": _FORMAT,
            "source": source,
            "namespace": state.namespace,
            "stream": state.stream,
            "state": state.state,
        }
        target = self._path(source, state.namespace, state.stream)
        with open(self.dir / ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # one writer at a time; released on close
            self._write(target, payload)

    def _write(self, target: Path, payload: dict[str, Any]) -> None:
        for stale in self.dir.glob(".state-*.tmp"):
            try:
                if time.time() - stale.stat().st_mtime > 3600:
                    stale.unlink()
            except OSError:
                pass
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".state-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                os.fchmod(fh.fileno(), 0o600)
                json.dump(payload, fh, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
            dfd = os.open(self.dir, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def load(self, source: str, namespace: Optional[str], stream: Optional[str]) -> Optional[dict[str, Any]]:
        try:
            payload = json.loads(self._path(source, namespace, stream).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict) or payload.get("format") != _FORMAT:
            return None
        if payload.get("source") != source:
            return None
        inner = payload.get("state")
        return inner if isinstance(inner, dict) else None

    def load_list(self, source: str, streams: Iterable[tuple[Optional[str], str]]) -> list[dict[str, Any]]:
        """The list to pass as `--state`: the inner state of each stream that has one."""
        out = []
        global_state = self.load(source, None, None)  # GLOBAL or LEGACY state has no stream
        if global_state is not None:
            out.append(global_state)
        for namespace, name in streams:
            inner = self.load(source, namespace, name)
            if inner is not None:
                out.append(inner)
        return out


class PrimaryKeyDeduper:
    """Drops rows already seen, by primary key.

    An incremental cursor is inclusive: a resumed run returns the last row of the
    previous run again (spike result). Pass the primary keys of the rows already
    delivered as `known`; `keep()` is False for those and for repeats in the run.
    `primary_key` is the connector's form: a list of field paths, `[["id"]]`.
    Set `remember_new=False` to hold only `known` and not grow with the run.
    """

    def __init__(self, primary_key: list[list[str]], known: Iterable[tuple] = (), remember_new: bool = True):
        if not primary_key:
            raise ValueError("A primary key is needed to drop repeated rows.")
        self._pk = [list(p) for p in primary_key]
        self._seen: set[tuple] = set(known)
        self._remember = remember_new

    def key_of(self, data: dict[str, Any]) -> tuple:
        values = []
        for path in self._pk:
            cur: Any = data
            for part in path:
                cur = cur.get(part) if isinstance(cur, dict) else None
            values.append(json.dumps(cur, sort_keys=True, default=str))
        return tuple(values)

    def keep(self, data: dict[str, Any]) -> bool:
        key = self.key_of(data)
        if key in self._seen:
            return False
        if self._remember:
            self._seen.add(key)
        return True
