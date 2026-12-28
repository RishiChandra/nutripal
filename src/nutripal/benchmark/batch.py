"""Run many Messages requests through the Message Batches API: half price, results within a day.

Built for the benchmark, where hundreds of independent Pass 1 calls need no answer right away:

- Each request is an ordinary Messages request under a ``custom_id`` (here, the dish id), minus
  what batches reject: the server-side refusal fallback.
- A batch usually ends within an hour, always within 24 hours (unfinished requests expire).
  Results stay downloadable for 29 days, come in any order, and are matched by ``custom_id``.
- Only succeeded requests are billed, at half price; prompt caching stacks on top.

A refusal comes back as a succeeded request whose message stopped with ``"refusal"``. The
caller treats it as a failure, and rerunning submits that request again (or, one call at a
time, lets the refusal fall back to another model).

:class:`PendingBatches` writes each batch's id to disk as soon as it is created, so a run that
is interrupted while waiting picks the batch up next time instead of paying for it again.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MAX_REQUESTS = 100_000  # per batch, the API's limit
MAX_BYTES = 200_000_000  # the API takes 256 MB; this leaves room for the envelope
CUSTOM_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


@dataclass
class BatchResult:
    custom_id: str
    message: Any | None  # the Message, when the request succeeded
    error: str | None = None  # otherwise why not: "errored (...)", "canceled", "expired"


class PendingBatches:
    """Batches submitted but not yet collected, in a small JSON file."""

    def __init__(self, path: Path):
        self.path = path

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text())

    def custom_ids(self) -> set[str]:
        return {cid for entry in self.entries() for cid in entry["custom_ids"]}

    def add(self, batch_id: str, custom_ids: list[str], **info: Any) -> None:
        entry = {
            "id": batch_id,
            "custom_ids": list(custom_ids),
            "submitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
            **info,
        }
        self._write([*self.entries(), entry])

    def remove(self, batch_id: str) -> None:
        self._write([entry for entry in self.entries() if entry["id"] != batch_id])

    def _write(self, entries: list[dict[str, Any]]) -> None:
        if not entries:
            self.path.unlink(missing_ok=True)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".tmp")
        partial.write_text(json.dumps(entries, indent=2))
        partial.replace(self.path)  # never a half-written file, even if interrupted


def chunks(
    requests: dict[str, dict[str, Any]],
    *,
    max_requests: int = MAX_REQUESTS,
    max_bytes: int = MAX_BYTES,
) -> list[dict[str, dict[str, Any]]]:
    """Split requests into batches the API accepts, in order."""
    out: list[dict[str, dict[str, Any]]] = []
    current: dict[str, dict[str, Any]] = {}
    size = 0
    for custom_id, params in requests.items():
        length = len(json.dumps(params))
        if current and (len(current) >= max_requests or size + length > max_bytes):
            out.append(current)
            current, size = {}, 0
        current[custom_id] = params
        size += length
    if current:
        out.append(current)
    return out


def submit(client: Any, requests: dict[str, dict[str, Any]]) -> str:
    """Create one batch from ``custom_id -> Messages params``; returns the batch id."""
    for custom_id, params in requests.items():
        if not CUSTOM_ID.match(custom_id):
            raise ValueError(f"custom_id {custom_id!r} must match {CUSTOM_ID.pattern}")
        if "fallbacks" in params or "betas" in params:
            raise ValueError("batches don't take the refusal fallback; send the plain request")
    batch = client.messages.batches.create(
        requests=[{"custom_id": cid, "params": params} for cid, params in requests.items()]
    )
    return batch.id


def wait(
    client: Any,
    batch_id: str,
    *,
    poll_seconds: float = 60.0,
    timeout_seconds: float | None = None,
    on_poll: Callable[[Any], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Any:
    """Poll until the batch ends, or ``timeout_seconds`` pass; returns its last status."""
    start = clock()
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        if on_poll is not None:
            on_poll(batch)
        if batch.processing_status == "ended":
            return batch
        if timeout_seconds is None:
            sleep(poll_seconds)
            continue
        left = timeout_seconds - (clock() - start)
        if left <= 0:
            return batch
        sleep(min(poll_seconds, left))


def submit_all(
    client: Any, pending: PendingBatches, requests: dict[str, dict[str, Any]], **info: Any
) -> list[str]:
    """Submit requests in as many batches as needed, each recorded as pending once created."""
    ids = []
    for part in chunks(requests):
        batch_id = submit(client, part)
        pending.add(batch_id, list(part), **info)
        ids.append(batch_id)
    return ids


def collect_pending(
    client: Any,
    pending: PendingBatches,
    handle: Callable[[dict[str, Any], BatchResult], None],
    *,
    poll_seconds: float = 60.0,
    timeout_seconds: float | None = None,
    on_poll: Callable[[Any], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[list[str], list[str]]:
    """Wait for each pending batch, give every result to ``handle``, then forget the batch.

    ``handle`` gets the pending entry (with the info given at submit) and one result. A batch
    is forgotten only after all its results are handled, so an interrupted run collects it
    again. ``timeout_seconds`` bounds the whole wait. Returns the ids of batches still running
    then, and of batches the API no longer has (deleted, or past the 29 days results are
    kept), which are forgotten so their requests can be submitted again.
    """
    deadline = None if timeout_seconds is None else clock() + timeout_seconds
    running: list[str] = []
    gone: list[str] = []
    for entry in pending.entries():
        left = None if deadline is None else max(0.0, deadline - clock())
        try:
            status = wait(client, entry["id"], poll_seconds=poll_seconds, timeout_seconds=left,
                          on_poll=on_poll, sleep=sleep, clock=clock)
            if status.processing_status != "ended":
                running.append(entry["id"])
                continue
            results = collect(client, entry["id"])
        except Exception as exc:
            if getattr(exc, "status_code", None) != 404:
                raise
            gone.append(entry["id"])
            pending.remove(entry["id"])
            continue
        for result in results:
            handle(entry, result)
        pending.remove(entry["id"])
    return running, gone


def collect(client: Any, batch_id: str) -> list[BatchResult]:
    """Every request's outcome in an ended batch."""
    results = []
    for entry in client.messages.batches.results(batch_id):
        result = entry.result
        if result.type == "succeeded":
            results.append(BatchResult(entry.custom_id, result.message))
        elif result.type == "errored":
            error = getattr(result, "error", None)
            inner = getattr(error, "error", error)
            detail = f"{getattr(inner, 'type', 'error')}: {getattr(inner, 'message', '')}"
            results.append(BatchResult(entry.custom_id, None, f"errored ({detail.strip(': ')})"))
        else:  # canceled, or expired after 24 hours
            results.append(BatchResult(entry.custom_id, None, result.type))
    return results
