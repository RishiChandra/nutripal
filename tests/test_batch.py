"""Tests for running the benchmark through the Message Batches API, against a fake client.

Covers pricing (cache tokens, the batch discount), the batch helpers (chunking, submitting,
polling, collecting, the pending-batch file), the frozen pilot prompt, and the benchmark
script's batched Pass 1: results saved, failures left to resubmit, nothing paid for twice.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nutripal.benchmark import batch
from nutripal.benchmark.pilot_prompt import (
    OUTPUT_FORMAT,
    SCHEMA,
    SYSTEM,
    USER,
    pilot_fingerprint,
    pilot_request,
)
from nutripal.config import Settings
from nutripal.model import pass1_request, pricing
from nutripal.model.prompts import PASS1_SYSTEM
from nutripal.schemas import Pass1Output

REPO = Path(__file__).resolve().parents[1]
BLANK = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}}


def _example(system: str) -> dict:
    """The JSON example a system prompt ends with (as in test_prompts)."""
    body = system.split("Output schema", 1)[1]
    body = body[body.index("{") : body.rindex("Return ONLY")]
    return json.loads(body[: body.rindex("}") + 1])


# --- pricing ------------------------------------------------------------------


def test_tokens_split_cache_writes_by_lifetime():
    usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=50,
        cache_creation_input_tokens=300,
        cache_read_input_tokens=40,
        cache_creation=SimpleNamespace(
            ephemeral_5m_input_tokens=200, ephemeral_1h_input_tokens=100
        ),
    )
    assert pricing.Tokens.of(usage) == pricing.Tokens(100, 50, 200, 100, 40)
    # a dict works the same; missing counts are zero
    assert pricing.Tokens.of({"input_tokens": 7, "output_tokens": 3}) == pricing.Tokens(7, 3)


def test_cost_counts_cache_tokens_and_halves_in_a_batch():
    million = pricing.Tokens(1_000_000, 1_000_000, 1_000_000, 1_000_000, 1_000_000)
    # claude-opus-5-5: $4 in, $20 out, 5-minute write 1.25x = $5, 1-hour write 2x = $8, read $0.20
    full = 4 + 20 + 5 + 8 + 0.20
    assert pricing.cost_usd("claude-opus-5-5", million) == pytest.approx(full)
    assert pricing.cost_usd("claude-opus-5-5", million, batch=True) == pytest.approx(full / 2)
    # without a listed read price, a cache read costs a tenth of input
    reads = pricing.Tokens(cache_read=1_000_000)
    assert pricing.cost_usd("claude-opus-5", reads) == pytest.approx(0.50)
    assert pricing.cost_usd("a-model-not-listed", million) is None


# --- a fake Message Batches API -----------------------------------------------


class NotFound(Exception):
    status_code = 404


class FakeBatches:
    """Stands in for ``client.messages.batches``."""

    def __init__(self):
        self.created: list[list[dict]] = []
        self.polls: dict[str, list[str]] = {}  # statuses to report in turn; the last one repeats
        self.outcomes: dict[str, list] = {}
        self.gone: set[str] = set()

    def create(self, *, requests):
        batch_id = f"msgbatch_{len(self.created) + 1:02d}"
        self.created.append(list(requests))
        self.polls.setdefault(batch_id, ["ended"])
        return SimpleNamespace(id=batch_id)

    def retrieve(self, batch_id):
        if batch_id in self.gone:
            raise NotFound(batch_id)
        states = self.polls[batch_id]
        state = states.pop(0) if len(states) > 1 else states[0]
        counts = SimpleNamespace(succeeded=0, errored=0, processing=0)
        return SimpleNamespace(id=batch_id, processing_status=state, request_counts=counts)

    def results(self, batch_id):
        return iter(self.outcomes[batch_id])


def fake_client(batches: FakeBatches):
    return SimpleNamespace(messages=SimpleNamespace(batches=batches))


def message(text: str, *, stop_reason: str = "end_turn"):
    usage = SimpleNamespace(input_tokens=4000, output_tokens=600, cache_creation_input_tokens=0,
                            cache_read_input_tokens=0, cache_creation=None)
    return SimpleNamespace(model="claude-opus-5-5", stop_reason=stop_reason, stop_details=None,
                           content=[SimpleNamespace(type="text", text=text)], usage=usage)


def succeeded(custom_id: str, msg):
    result = SimpleNamespace(type="succeeded", message=msg)
    return SimpleNamespace(custom_id=custom_id, result=result)


def errored(custom_id: str, text: str):
    inner = SimpleNamespace(type="invalid_request_error", message=text)
    result = SimpleNamespace(type="errored", error=SimpleNamespace(type="error", error=inner))
    return SimpleNamespace(custom_id=custom_id, result=result)


def without_result(custom_id: str, kind: str):
    return SimpleNamespace(custom_id=custom_id, result=SimpleNamespace(type=kind))


# --- the batch helpers --------------------------------------------------------


def test_chunks_split_by_count_and_by_size():
    requests = {f"d{i}": {"x": "a" * 10} for i in range(5)}
    by_count = batch.chunks(requests, max_requests=2)
    assert [list(part) for part in by_count] == [["d0", "d1"], ["d2", "d3"], ["d4"]]
    size = len(json.dumps({"x": "a" * 10}))
    assert [len(part) for part in batch.chunks(requests, max_bytes=3 * size)] == [3, 2]
    assert batch.chunks({}) == []


def test_submit_checks_ids_and_refuses_the_refusal_fallback():
    batches = FakeBatches()
    client = fake_client(batches)
    assert batch.submit(client, {"dish_1": {"model": "m"}}) == "msgbatch_01"
    assert batches.created == [[{"custom_id": "dish_1", "params": {"model": "m"}}]]
    with pytest.raises(ValueError, match="custom_id"):
        batch.submit(client, {"dish 1": {"model": "m"}})
    with pytest.raises(ValueError, match="fallback"):
        batch.submit(client, {"dish_1": {"model": "m", "fallbacks": "default"}})
    assert len(batches.created) == 1


def test_pending_batches_stay_on_disk_until_collected(tmp_path):
    path = tmp_path / "pass1" / "pending-batches.json"
    pending = batch.PendingBatches(path)
    assert pending.entries() == [] and pending.custom_ids() == set()
    pending.add("b1", ["d1", "d2"], model="m")
    pending.add("b2", ["d3"], model="m")
    later = batch.PendingBatches(path)  # what the next run sees
    assert [entry["id"] for entry in later.entries()] == ["b1", "b2"]
    assert later.entries()[0]["model"] == "m"
    assert later.custom_ids() == {"d1", "d2", "d3"}
    later.remove("b1")
    assert pending.custom_ids() == {"d3"}
    later.remove("b2")
    assert not path.exists()


def test_wait_polls_until_the_batch_ends():
    batches = FakeBatches()
    batches.polls["b"] = ["in_progress", "in_progress", "ended"]
    slept, seen = [], []
    status = batch.wait(fake_client(batches), "b", poll_seconds=30,
                        on_poll=lambda s: seen.append(s.processing_status), sleep=slept.append)
    assert status.processing_status == "ended"
    assert seen == ["in_progress", "in_progress", "ended"] and slept == [30, 30]


def test_wait_gives_up_when_the_time_runs_out():
    batches = FakeBatches()
    batches.polls["b"] = ["in_progress"]
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    status = batch.wait(fake_client(batches), "b", poll_seconds=60, timeout_seconds=150,
                        sleep=sleep, clock=lambda: now[0])
    assert status.processing_status == "in_progress"
    assert now[0] == 150  # the last sleep is cut to the time left


def test_collect_reports_every_outcome():
    batches = FakeBatches()
    msg = message("{}")
    batches.outcomes["b"] = [
        succeeded("d1", msg),
        errored("d2", "Could not process image"),
        without_result("d3", "expired"),
        without_result("d4", "canceled"),
    ]
    results = batch.collect(fake_client(batches), "b")
    assert [(r.custom_id, r.message is msg, r.error) for r in results] == [
        ("d1", True, None),
        ("d2", False, "errored (invalid_request_error: Could not process image)"),
        ("d3", False, "expired"),
        ("d4", False, "canceled"),
    ]


def test_an_interrupted_wait_resumes_without_submitting_again(tmp_path):
    batches = FakeBatches()
    client = fake_client(batches)
    pending = batch.PendingBatches(tmp_path / "pending.json")
    ids = batch.submit_all(client, pending, {"d1": {"model": "m"}, "d2": {"model": "m"}}, model="m")
    assert ids == ["msgbatch_01"] and pending.custom_ids() == {"d1", "d2"}
    batches.polls["msgbatch_01"] = ["in_progress", "ended"]
    batches.outcomes["msgbatch_01"] = [
        succeeded("d2", message("{}")),
        succeeded("d1", message("{}")),
    ]
    handled = []

    def handle(entry, result):
        handled.append((entry["model"], result.custom_id))

    # the first run stops waiting at once: the batch stays pending
    running, gone = batch.collect_pending(client, pending, handle, timeout_seconds=0)
    assert (running, gone, handled) == (["msgbatch_01"], [], [])
    assert pending.custom_ids() == {"d1", "d2"}

    # the next run collects it; results come in any order
    running, gone = batch.collect_pending(client, pending, handle, sleep=lambda s: None)
    assert (running, gone) == ([], [])
    assert sorted(handled) == [("m", "d1"), ("m", "d2")]
    assert pending.entries() == []
    assert len(batches.created) == 1


def test_a_batch_stays_pending_if_handling_its_results_fails(tmp_path):
    batches = FakeBatches()
    client = fake_client(batches)
    pending = batch.PendingBatches(tmp_path / "pending.json")
    batch.submit_all(client, pending, {"d1": {"model": "m"}})
    batches.outcomes["msgbatch_01"] = [succeeded("d1", message("{}"))]

    def handle(entry, result):
        raise OSError("disk full")

    with pytest.raises(OSError):
        batch.collect_pending(client, pending, handle)
    assert pending.custom_ids() == {"d1"}


def test_a_batch_the_api_no_longer_has_is_forgotten(tmp_path):
    batches = FakeBatches()
    batches.gone.add("msgbatch_old")
    pending = batch.PendingBatches(tmp_path / "pending.json")
    pending.add("msgbatch_old", ["d1"])
    running, gone = batch.collect_pending(fake_client(batches), pending, lambda e, r: None)
    assert (running, gone) == ([], ["msgbatch_old"])
    assert pending.entries() == []


# --- the pilot's prompt -------------------------------------------------------


def test_the_frozen_pilot_prompt_finds_the_pilots_saved_results():
    # The pilot's Pass 1 results are saved under this name; a different one would pay again.
    assert pilot_fingerprint("claude-opus-5-5") == "c3c144e1fec4"


def test_the_pilot_request_is_sent_as_the_pilot_sent_it():
    request = pilot_request([BLANK], model="claude-opus-5-5", max_tokens=16000)
    assert request["system"] == SYSTEM  # one string, no cache marker
    content = [BLANK, {"type": "text", "text": USER}]  # no photo label
    assert request["messages"] == [{"role": "user", "content": content}]
    assert request["output_config"] == {"format": OUTPUT_FORMAT}  # no effort
    assert "brand" not in OUTPUT_FORMAT["schema"]["$defs"]["Pass1Item"]["properties"]


def test_answers_in_the_pilots_schema_fit_todays():
    assert Pass1Output.model_validate(_example(SYSTEM)).items[0].brand is None
    today = Pass1Output.model_json_schema()
    for name, definition in today["$defs"].items():
        if name in SCHEMA["$defs"]:
            assert set(definition.get("required", [])) <= set(SCHEMA["$defs"][name]["properties"])
    assert set(today.get("required", [])) <= set(SCHEMA["properties"])


# --- the benchmark script's batched Pass 1 ------------------------------------


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import benchmark_nutrition5k

    return benchmark_nutrition5k


def _batched(bench, tmp_path, batches, plates, *, budget=1.0):
    settings = Settings(_env_file=None, default_model="claude-opus-5-5")
    cached = []

    def request(images, cache):
        cached.append(cache)
        return pass1_request([BLANK], settings=settings, cache_system=cache)

    def record_of(dish_id, pass1, calls, cost, **extra):
        return {"dish_id": dish_id, "pass1": pass1.model_dump(mode="json"), "cost_usd": cost,
                "calls": calls, **extra}

    arm = bench.Arm("current", "fingerprint", 0.035, request)
    pending = batch.PendingBatches(tmp_path / "pending-batches.json")
    args = argparse.Namespace(budget=budget, poll_seconds=0, wait_minutes=None)
    failures, spent = bench.run_batched(arm, plates, lambda d: [], record_of, tmp_path, pending,
                                        fake_client(batches), settings, 0.0175, args)
    return failures, spent, pending, cached


def test_batched_pass1_saves_answers_and_leaves_failures_to_resubmit(bench, tmp_path):
    batches = FakeBatches()
    answer = json.dumps(_example(PASS1_SYSTEM))
    batches.outcomes["msgbatch_01"] = [
        succeeded("dish_a", message(answer)),
        succeeded("dish_b", message("", stop_reason="refusal")),
        errored("dish_c", "Could not process image"),
    ]
    failures, spent, pending, cached = _batched(bench, tmp_path, batches,
                                                ["dish_a", "dish_b", "dish_c"])

    params = batches.created[0][0]["params"]
    assert "fallbacks" not in params and "betas" not in params
    assert params["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert cached == [True, True, True]

    one_call = (4000 * 4.00 + 600 * 20.00) / 1_000_000 / 2  # list price, halved
    saved = json.loads((tmp_path / "dish_a.json").read_text())
    assert saved["batch_id"] == "msgbatch_01"
    assert saved["cost_usd"] == pytest.approx(one_call)
    assert saved["calls"][0]["input"] == 4000 and saved["calls"][0]["stop_reason"] == "end_turn"
    assert Pass1Output.model_validate(saved["pass1"]).items[0].brand == "Coca-Cola"

    # the refusal and the error aren't saved, so the next run submits them again
    assert not (tmp_path / "dish_b.json").exists() and not (tmp_path / "dish_c.json").exists()
    assert [f["dish_id"] for f in failures] == ["dish_b", "dish_c"]
    assert failures[0]["error"].startswith("PassError: claude-opus-5-5 declined")
    assert failures[1]["error"] == "errored (invalid_request_error: Could not process image)"
    assert spent == pytest.approx(2 * one_call)  # a refusal is billed; an errored request isn't
    assert pending.entries() == []


def test_batched_pass1_submits_only_what_the_budget_allows(bench, tmp_path):
    batches = FakeBatches()
    batches.outcomes["msgbatch_01"] = []
    _batched(bench, tmp_path, batches, ["d1", "d2", "d3"], budget=0.04)  # 2 x $0.0175 fit
    assert [r["custom_id"] for r in batches.created[0]] == ["d1", "d2"]
