"""Automated Unit, Adversarial & ASGI Handler Integration Tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from starlette.requests import Request
from starlette.websockets import WebSocketDisconnect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from streamshield import LABELS  # noqa: E402
from streamshield.classifier import load_or_train_classifier  # noqa: E402
from streamshield.normalizer import normalize_message  # noqa: E402
from streamshield.policy import AuditStore, PolicyConfig, StreamModerationEngine  # noqa: E402
from streamshield.server import (  # noqa: E402
    get_audit,
    get_evaluation,
    get_metrics,
    health,
    index,
    moderate_batch,
    moderate_single,
    review_audit_event,
    update_policy,
    ws_stream,
)


def _run_coro(coro: Any) -> Any:
    """Drive non-blocking async handlers synchronously (avoids Windows sandbox socketpair)."""
    try:
        coro.send(None)
    except StopIteration as exc:
        return exc.value
    raise RuntimeError("Coroutine yielded unexpectedly while waiting on external I/O")


def _make_request(
    method: str = "GET",
    path: str = "/",
    payload: dict[str, Any] | None = None,
    query_string: str = "",
    path_params: dict[str, str] | None = None,
) -> Request:
    raw_body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    headers = [(b"host", b"testserver")]
    if payload is not None:
        headers.append((b"content-type", b"application/json"))

    scope: dict[str, Any] = {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": query_string.encode("ascii"),
        "headers": headers,
        "path_params": path_params or {},
    }
    sent = False

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    return Request(scope, receive)


class _MockWebSocket:
    """Minimal in-memory WebSocket double compatible with Starlette's WebSocketRoute handler."""

    def __init__(self, incoming_messages: list[dict[str, Any]]) -> None:
        self._incoming = [json.dumps(m) for m in incoming_messages]
        self.accepted = False
        self.sent_messages: list[dict[str, Any]] = []

    async def accept(self) -> None:
        self.accepted = True

    async def receive_text(self) -> str:
        if not self._incoming:
            raise WebSocketDisconnect(code=1000)
        return self._incoming.pop(0)

    async def send_text(self, data: str) -> None:
        self.sent_messages.append(json.loads(data))


class TestNormalizer(unittest.TestCase):
    def test_zero_width_and_leetspeak_normalization(self) -> None:
        raw = "Y0u\u200b @r3 tr@sh!!"
        res = normalize_message(raw)
        self.assertTrue(res.had_invisible_chars)
        self.assertGreater(res.obfuscation_score, 0.3)
        self.assertIn("you", res.normalized_text)
        self.assertIn("are", res.normalized_text)
        self.assertIn("trash", res.normalized_text)

    def test_spaced_obfuscation_collapsing(self) -> None:
        res = normalize_message("p a t h e t i c   l o s e r")
        self.assertTrue(res.had_spaced_obfuscation)
        self.assertIn("pathetic", res.normalized_text)
        self.assertIn("loser", res.normalized_text)

    def test_url_and_mention_signal_extraction(self) -> None:
        res = normalize_message("@user1 @user2 FREE NITRO http://scam-gift.xyz")
        self.assertEqual(res.mention_count, 2)
        self.assertEqual(res.url_count, 1)
        self.assertIn("__url__", res.normalized_text)
        self.assertIn("__mention__", res.normalized_text)


class TestClassifierAndPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.clf = load_or_train_classifier()

    def test_multi_label_and_explainability(self) -> None:
        out = self.clf.predict("Shut the f*ck up you worthless piece of trash", explain=True)
        self.assertIn("harassment", out.predicted_labels)
        self.assertIn("severe_toxicity", out.predicted_labels)
        self.assertLess(out.latency_ms, 50.0)
        self.assertTrue(len(out.top_attributions["harassment"]) > 0)

    def test_hard_negative_gaming_banter_allowed(self) -> None:
        out = self.clf.predict("You killed that final boss with 1 HP left, GG!", explain=False)
        self.assertEqual(out.predicted_labels, [])

    def test_adversarial_slur_evasion_caught(self) -> None:
        out = self.clf.predict("r e t a r d   g e t   o u t   o f   c h a t", explain=False)
        self.assertIn("hate_speech_slurs", out.predicted_labels)

    def test_phishing_spam_caught(self) -> None:
        out = self.clf.predict("FREE DISCORD NITRO CLAIM NOW -> http://nitro-gift.xyz/claim", explain=False)
        self.assertIn("spam", out.predicted_labels)

    def test_flood_detection_and_audit_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            audit = AuditStore(Path(tmpdir) / "audit.db")
            engine = StreamModerationEngine(
                policy=PolicyConfig(flood_window_sec=10.0, flood_max_messages=3, duplicate_threshold=2),
                audit_store=audit,
            )
            msg = "Hello check out my channel!"
            events = []
            for _ in range(3):
                out = self.clf.predict(msg, explain=False)
                events.append(engine.evaluate(out, username="spam_bot_1", channel="#live"))

            self.assertEqual(events[0]["action"], "ALLOW")
            self.assertTrue(events[-1]["flood_detected"])
            self.assertEqual(events[-1]["action"], "AUTO_BLOCK")

            ok = engine.record_human_feedback(events[-1]["event_id"], "CONFIRMED_VIOLATION")
            self.assertTrue(ok)
            stored = audit.list_recent(limit=5)
            self.assertEqual(stored[0]["human_status"], "CONFIRMED_VIOLATION")


class TestServerHandlers(unittest.TestCase):
    def test_ui_and_rest_handlers(self) -> None:
        page_resp = _run_coro(index(_make_request("GET", "/")))
        self.assertEqual(page_resp.status_code, 200)
        self.assertTrue(Path(page_resp.path).exists())

        health_resp = _run_coro(health(_make_request("GET", "/api/v1/health")))
        health_data = json.loads(health_resp.body)
        self.assertEqual(health_data["status"], "healthy")
        self.assertEqual(health_data["labels"], list(LABELS))

        mod_resp = _run_coro(
            moderate_single(
                _make_request(
                    "POST",
                    "/api/v1/moderate",
                    {"username": "tester", "text": "y0u @r3 tr@sh, d3l3t3 y0ur @cc0unt m0r0n"},
                )
            )
        )
        mod_data = json.loads(mod_resp.body)
        self.assertIn(mod_data["action"], ("FLAG_REVIEW", "AUTO_BLOCK"))
        self.assertIn("harassment", mod_data["triggered_labels"])

        batch_resp = _run_coro(
            moderate_batch(
                _make_request(
                    "POST",
                    "/api/v1/moderate/batch",
                    {
                        "messages": [
                            {"username": "u1", "text": "GG everyone, great match!"},
                            {"username": "u2", "text": "CLAIM FREE CRYPTO http://scam.xyz"},
                        ]
                    },
                )
            )
        )
        batch_data = json.loads(batch_resp.body)
        self.assertEqual(batch_data["count"], 2)
        self.assertEqual(batch_data["results"][0]["action"], "ALLOW")
        self.assertIn("spam", batch_data["results"][1]["triggered_labels"])

        eval_resp = _run_coro(get_evaluation(_make_request("GET", "/api/v1/evaluation")))
        eval_data = json.loads(eval_resp.body)
        self.assertGreater(eval_data["test_metrics"]["micro_f1"], 0.80)

        metrics_resp = _run_coro(get_metrics(_make_request("GET", "/api/v1/metrics")))
        metrics_data = json.loads(metrics_resp.body)
        self.assertGreaterEqual(metrics_data["total_processed"], 3)

        pol_resp = _run_coro(
            update_policy(_make_request("POST", "/api/v1/policy", {"flag_thresholds": {"spam": 0.42}}))
        )
        self.assertEqual(json.loads(pol_resp.body)["policy"]["flag_thresholds"]["spam"], 0.42)

        audit_resp = _run_coro(get_audit(_make_request("GET", "/api/v1/audit")))
        audit_events = json.loads(audit_resp.body)["events"]
        self.assertGreaterEqual(len(audit_events), 1)
        rev_resp = _run_coro(
            review_audit_event(
                _make_request(
                    "POST",
                    f"/api/v1/audit/{mod_data['event_id']}/review",
                    {"decision": "CONFIRMED_VIOLATION"},
                    path_params={"event_id": mod_data["event_id"]},
                )
            )
        )
        self.assertEqual(rev_resp.status_code, 200)

    def test_websocket_stream_handler(self) -> None:
        ws = _MockWebSocket(
            [
                {"type": "ping"},
                {
                    "type": "chat",
                    "username": "ws_user",
                    "channel": "#live-main",
                    "text": "Get out of this chat you filthy f@gg0t",
                },
            ]
        )
        _run_coro(ws_stream(ws))  # type: ignore[arg-type]
        self.assertTrue(ws.accepted)
        msg_types = [m["type"] for m in ws.sent_messages]
        self.assertIn("snapshot", msg_types)
        self.assertIn("pong", msg_types)
        self.assertIn("moderation_event", msg_types)
        evt = next(m["event"] for m in ws.sent_messages if m["type"] == "moderation_event")
        self.assertEqual(evt["username"], "ws_user")
        self.assertIn("hate_speech_slurs", evt["triggered_labels"])


if __name__ == "__main__":
    unittest.main()
