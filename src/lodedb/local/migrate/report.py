"""Payload-free reporting helpers for the migration toolkit.

Every artifact the migrator emits (the plan, the ``migration.json`` manifest, any
log line) must keep LodeDB's privacy boundary: counts, bytes, timings, ids or id
hashes, dimensions, versions, and warnings only, never raw documents, queries,
vectors, embeddings, payloads, or credentials. The helpers here are the single
place that knows how to redact a connection string and how to fingerprint ids and
source locations without leaking their contents.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from typing import Any
from urllib.parse import parse_qsl, unquote

# Connection-string shapes we redact in plans/manifests/logs. We never store a raw
# DSN; we store its scheme + a short hash so two runs against the same source are
# comparable without the credential or host ever touching disk.
_URL_RE = re.compile(r"^(?P<scheme>[a-zA-Z][a-zA-Z0-9+.\-]*)://")
# Hosts that are safe to connect to without an explicit remote override.
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", ""})
# A libpq key/value DSN (``host=db password=pw dbname=app``) has no ``scheme://`` but can
# still carry a host and a credential.
_KV_DSN_RE = re.compile(r"(?:^|\s)(?:host|hostaddr|password|sslpassword)\s*=", re.IGNORECASE)
_KV_SECRET_RE = re.compile(r"(?:^|\s)(?:ssl)?password\s*=", re.IGNORECASE)
_KV_HOST_RE = re.compile(
    r"(?:^|\s)(?P<key>hostaddr|host)\s*=\s*(?P<val>'(?:[^'\\]|\\.)*'|\S*)", re.IGNORECASE
)
# libpq URI query parameters that carry a credential.
_SECRET_QUERY_KEYS = frozenset({"password", "sslpassword"})


def hash_id(value: str) -> str:
    """Returns a short, stable, non-reversible fingerprint of one id.

    Used wherever a report needs to reference a specific row (a skipped id, a
    sampled id) without writing the id itself. The hash is salted with a fixed
    domain tag so it cannot be confused with any other id hash in the codebase.
    """

    digest = hashlib.sha256(("lodedb-migrate-id\x00" + str(value)).encode("utf-8")).hexdigest()
    return digest[:16]


def hash_ids(values: Iterable[str]) -> list[str]:
    """Returns short id fingerprints for a collection of ids, order preserved."""

    return [hash_id(value) for value in values]


def fingerprint_text(value: str) -> str:
    """Returns a short content fingerprint of an opaque blob (e.g. a file path).

    The fingerprint lets a manifest record *which* source it read from (so a
    resume/validate can confirm it is the same source) without recording the
    path or its contents verbatim.
    """

    digest = hashlib.sha256(("lodedb-migrate-loc\x00" + str(value)).encode("utf-8")).hexdigest()
    return digest[:16]


def redact_connection_string(value: str) -> str:
    """Returns a credential-free, log-safe rendering of a connection string.

    A DSN such as ``postgresql://user:pw@db.example.com:5432/app`` becomes
    ``postgresql://<redacted>``, enough to show the provider scheme without ever
    surfacing the username, password, host, port, or database name. A bare path or
    name (no ``scheme://``) is treated as non-secret and returned unchanged.
    """

    match = _URL_RE.match(value)
    if match is None:
        return "postgresql://<redacted>" if _KV_DSN_RE.search(value) else value
    return f"{match.group('scheme')}://<redacted>"


def _split_hosts(value: str) -> list[str]:
    """Splits a libpq host list (``h1:5432,h2``) into bare, percent-decoded hosts."""

    hosts: list[str] = []
    for entry in value.split(","):
        entry = unquote(entry)
        if entry.startswith("["):
            end = entry.find("]")
            hosts.append(entry[1:end] if end != -1 else entry[1:])
        elif entry.startswith("/"):
            hosts.append(entry)  # a Unix-socket directory
        else:
            hosts.append(entry.split(":", 1)[0])
    return hosts


def uri_query(value: str) -> dict[str, list[str]]:
    """Returns the lower-cased query parameters of a ``scheme://`` URI (fragment dropped)."""

    if _URL_RE.match(value) is None or "?" not in value:
        return {}
    query = value.split("?", 1)[1].split("#", 1)[0]
    params: dict[str, list[str]] = {}
    for key, val in parse_qsl(query, keep_blank_values=True):
        params.setdefault(key.lower(), []).append(val)
    return params


def has_inline_secret(value: str) -> bool:
    """True when a connection string carries a credential (userinfo or ``password=``)."""

    match = _URL_RE.match(value)
    if match is None:
        return _KV_SECRET_RE.search(value) is not None
    return "@" in value or any(k in _SECRET_QUERY_KEYS for k in uri_query(value))


def _uri_hosts(value: str) -> tuple[list[str], list[str], list[str]]:
    """Returns the (authority, ``?host=``, ``?hostaddr=``) host lists of a URI."""

    match = _URL_RE.match(value)
    assert match is not None
    authority = re.split(r"[/?#]", value[match.end() :], maxsplit=1)[0]
    if "@" in authority:
        authority = authority.rsplit("@", 1)[1]
    params = uri_query(value)
    return (
        _split_hosts(authority),
        [h for v in params.get("host", []) for h in _split_hosts(v)],
        [h for v in params.get("hostaddr", []) for h in _split_hosts(v)],
    )


def connection_host(value: str) -> str | None:
    """Extracts the host from a URL-style connection string, if present.

    Returns ``None`` for a non-URL value (a path/name) and for a URL with no host.
    A libpq ``?host=`` / ``?hostaddr=`` query parameter overrides an empty or local
    authority, and a multi-host list is returned comma-joined. Used only to decide
    local vs remote; the host itself is never written to a report.
    """

    if _URL_RE.match(value) is None:
        return None
    authority, host_q, addr_q = _uri_hosts(value)
    hosts = host_q or addr_q or authority
    joined = ",".join(hosts)
    return joined if joined.strip(",") else None


def is_local_source(value: str) -> bool:
    """Returns True when a source is local (a filesystem path or a loopback host).

    A non-URL value is a path/collection name on this machine, except a libpq
    key/value DSN, whose ``host=`` / ``hostaddr=`` entries are checked. A URL is local
    only when *every* host it names (authority, ``?host=``, ``?hostaddr=``, including
    each entry of a comma-separated list) is loopback or a Unix-socket directory. This
    is the gate the direct pgvector path uses before connecting without
    ``--allow-remote-source``.
    """

    if _URL_RE.match(value) is None:
        hosts: list[str] = []
        for m in _KV_HOST_RE.finditer(value):
            hosts.extend(_split_hosts(m.group("val").strip("'")))
        return all(_is_local_host(h) for h in hosts)
    return all(_is_local_host(h) for hs in _uri_hosts(value) for h in hs)


def _is_local_host(host: str) -> bool:
    return host.lower() in _LOCAL_HOSTS or host.startswith("/")


def assert_payload_free(report: Any, *, where: str = "report") -> None:
    """Best-effort guard that no obvious raw-text/credential key leaked into a report.

    Walks a JSON-ish structure and raises :class:`ValueError` if it finds a key
    that should never appear in a payload-free artifact (``text``, ``vector``,
    ``password``, …). It is a defensive backstop, not a substitute for building
    reports out of redacted fields in the first place; tests assert on it so a
    future field addition that leaks is caught.
    """

    banned_keys = {
        "text",
        "texts",
        "page_content",
        "content",
        "document",
        "documents",
        "vector",
        "vectors",
        "embedding",
        "embeddings",
        "payload",
        "payloads",
        "query",
        "queries",
        "password",
        "secret",
        "token",
        "api_key",
        "connection_string",
        "dsn",
    }

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                if isinstance(key, str) and key.lower() in banned_keys:
                    raise ValueError(
                        f"{where} leaked a non-payload-free key {key!r} at {path or '<root>'}"
                    )
                _walk(child, f"{path}.{key}" if path else str(key))
        elif isinstance(node, (list, tuple)):
            for index, child in enumerate(node):
                _walk(child, f"{path}[{index}]")

    _walk(report, "")


def sample_indices(count: int, *, limit: int) -> list[int]:
    """Returns up to ``limit`` evenly spread indices over ``range(count)``.

    Used to pick a representative sample of rows to validate (ids/metadata/text
    parity) without materializing the whole corpus or biasing toward the head.
    """

    if count <= 0 or limit <= 0:
        return []
    if count <= limit:
        return list(range(count))
    step = count / float(limit)
    seen: list[int] = []
    used: set[int] = set()
    for k in range(limit):
        index = int(k * step)
        if index >= count:
            index = count - 1
        if index not in used:
            used.add(index)
            seen.append(index)
    return seen


def take_sample(values: Sequence[str], *, limit: int) -> list[str]:
    """Returns a representative sample of values using :func:`sample_indices`."""

    return [values[i] for i in sample_indices(len(values), limit=limit)]
