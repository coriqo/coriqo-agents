"""Source manifests: keyed fingerprints of a retrieval library, memory store or fine-tuning set (AG-6b).

Coriqo never receives the content. For each chunk your agent retrieves, this computes

    cid = HMAC-SHA256(key, chunk_id)          ch = HMAC-SHA256(key, normalise(text))

with a key you hold and never send, builds a Merkle root over the sorted pairs, and returns the manifest
body for POST /api/v1/agents/sources/manifests (`CoriqoAgentClient.post_manifest`). The source must first be
registered in Coriqo by a person, naming the sending account and `key_fingerprint(key)`. Because the key stays
with you, nobody holding a copy of a document can check whether it is in your library.

`hash_scheme="sha256"` drops the key (plain sha256 of the chunk id and text). It is simpler, and it is
recorded in the manifest, but a known document can then be matched against it.

The Merkle root and normalisation are the same in the TypeScript SDK (`buildManifest`) and on the server
(api/utils/slow_drift.py): leaf = sha256("cid:ch"), parent = sha256(left + right) over the hex strings, an
odd node carried up unchanged, no chunks = sha256("").
"""
from __future__ import annotations

import hashlib
import hmac
import re
import unicodedata
from datetime import datetime, timezone
from typing import Iterable

KINDS = ("retrieval_corpus", "memory_store", "fine_tune_set")
HMAC = "hmac-sha256"
PLAIN = "sha256"
#: The source key a person registered on the agent's Monitoring tab; uploads to any other key get 404.
SOURCE_KEY = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def normalise(text: str | bytes) -> bytes:
    """NFC, CRLF and CR to LF, trailing spaces stripped from each line, outer blank lines dropped: so a
    file saved on another machine fingerprints the same."""
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip("\n").encode("utf-8")


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def merkle_root(pairs: Iterable[tuple[str, str] | list[str]]) -> str:
    level = [_h(f"{c}:{h}") for c, h in sorted((str(p[0]), str(p[1])) for p in pairs)]
    if not level:
        return _h("")
    while len(level) > 1:
        nxt = [_h(level[i] + level[i + 1]) for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return level[0]


def key_fingerprint(key: bytes) -> str:
    """The first 16 hex characters of sha256(key): tells Coriqo when the key changed, not the key."""
    return hashlib.sha256(key).hexdigest()[:16]


def fingerprint(value: str | bytes, key: bytes | None, *, scheme: str = HMAC) -> str:
    data = value.encode("utf-8") if isinstance(value, str) else value
    if scheme == PLAIN:
        return hashlib.sha256(data).hexdigest()
    if not key:
        raise ValueError("a key is required for hmac-sha256; pass key=... or hash_scheme='sha256'")
    return hmac.new(key, data, hashlib.sha256).hexdigest()


def build_manifest(
    *, chunks: Iterable[tuple[str, str | bytes]], source_key: str, kind: str = "retrieval_corpus",
    key: bytes | None = None, hash_scheme: str = HMAC, source_name: str | None = None,
    taken_at: datetime | None = None,
) -> dict:
    """The manifest body. `chunks` is (your chunk id, chunk text) for every chunk the agent retrieves.
    `source_key` is the key a person registered for this source in Coriqo; the agents it covers, its sender and
    its key fingerprint come from that registration, never from the upload."""
    if not SOURCE_KEY.match(str(source_key or "")):
        raise ValueError("source_key must be the key registered for this source in Coriqo (1 to 128 letters, "
                         "digits, dots, dashes, colons or underscores)")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if hash_scheme not in (HMAC, PLAIN):
        raise ValueError("hash_scheme must be 'hmac-sha256' or 'sha256'")
    pairs = []
    seen: set[str] = set()
    for chunk_id, text in chunks:
        cid = fingerprint(str(chunk_id), key, scheme=hash_scheme)
        if cid in seen:
            raise ValueError(f"chunk id {chunk_id!r} appears twice; each chunk needs its own id")
        seen.add(cid)
        pairs.append([cid, fingerprint(normalise(text), key, scheme=hash_scheme)])
    pairs.sort()
    body = {
        "v": 1, "source_key": source_key, "kind": kind, "hash_scheme": hash_scheme,
        "taken_at": (taken_at or datetime.now(timezone.utc)).isoformat(),
        "key_fingerprint": key_fingerprint(key) if hash_scheme == HMAC else "0" * 16,
        "chunks": pairs, "merkle_root": merkle_root(pairs),
    }
    if source_name:
        body["source_name"] = source_name
    return body
