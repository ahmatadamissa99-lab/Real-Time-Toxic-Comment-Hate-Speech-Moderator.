"""Real-Time Stream Policy Engine, Flood Detector & Audit Telemetry.

Combines ML multi-label probabilities with stateful per-user sliding-window
behavioral signals (rapid message bursts, duplicate copypasta flooding) to
render deterministic moderation actions: ALLOW, FLAG_REVIEW, or AUTO_BLOCK.
"""

from __future__ import annotations

import contextlib
import sqlite3
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from streamshield import LABELS
from streamshield.classifier import ClassificationOutput

DEFAULT_AUDIT_DB = Path(__file__).resolve().parents[2] / "data" / "moderation_audit.db"


@dataclass
class PolicyConfig:
    """Configurable per-label decision thresholds and stream flood rules."""

    flag_thresholds: dict[str, float] = field(
        default_factory=lambda: {
            "harassment": 0.45,
            "hate_speech_slurs": 0.40,
            "spam": 0.45,
            "severe_toxicity": 0.48,
        }
    )
    block_thresholds: dict[str, float] = field(
        default_factory=lambda: {
            "harassment": 0.72,
            "hate_speech_slurs": 0.65,
            "spam": 0.72,
            "severe_toxicity": 0.75,
        }
    )
    flood_window_sec: float = 10.0
    flood_max_messages: int = 5
    duplicate_threshold: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "flag_thresholds": dict(self.flag_thresholds),
            "block_thresholds": dict(self.block_thresholds),
            "flood_window_sec": self.flood_window_sec,
            "flood_max_messages": self.flood_max_messages,
            "duplicate_threshold": self.duplicate_threshold,
        }

    def update(self, payload: dict[str, Any]) -> None:
        if "flag_thresholds" in payload and isinstance(payload["flag_thresholds"], dict):
            for k, v in payload["flag_thresholds"].items():
                if k in LABELS:
                    self.flag_thresholds[k] = max(0.05, min(0.95, float(v)))
        if "block_thresholds" in payload and isinstance(payload["block_thresholds"], dict):
            for k, v in payload["block_thresholds"].items():
                if k in LABELS:
                    self.block_thresholds[k] = max(0.10, min(0.99, float(v)))
        if "flood_max_messages" in payload:
            self.flood_max_messages = max(2, min(50, int(payload["flood_max_messages"])))


class AuditStore:
    """Lightweight thread-safe SQLite store for flagged & reviewed moderation events."""

    def __init__(self, db_path: Path = DEFAULT_AUDIT_DB) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    def _init_db(self) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS moderation_events (
                        event_id TEXT PRIMARY KEY,
                        timestamp REAL NOT NULL,
                        username TEXT NOT NULL,
                        channel TEXT NOT NULL,
                        raw_text TEXT NOT NULL,
                        normalized_text TEXT NOT NULL,
                        action TEXT NOT NULL,
                        triggered_labels TEXT NOT NULL,
                        max_score REAL NOT NULL,
                        latency_ms REAL NOT NULL,
                        flood_detected INTEGER NOT NULL DEFAULT 0,
                        human_status TEXT NOT NULL DEFAULT 'PENDING'
                    )
                    """
                )

    def record_event(self, event: dict[str, Any]) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO moderation_events (
                        event_id, timestamp, username, channel, raw_text,
                        normalized_text, action, triggered_labels, max_score,
                        latency_ms, flood_detected, human_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event["event_id"],
                        event["timestamp"],
                        event["username"],
                        event["channel"],
                        event["raw_text"],
                        event["normalized_text"],
                        event["action"],
                        ",".join(event["triggered_labels"]),
                        event["max_score"],
                        event["latency_ms"],
                        1 if event["flood_detected"] else 0,
                        event.get("human_status", "PENDING"),
                    ),
                )

    def update_human_decision(self, event_id: str, decision: str) -> bool:
        with self._lock, contextlib.closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    "UPDATE moderation_events SET human_status = ? WHERE event_id = ?",
                    (decision, event_id),
                )
                return cur.rowcount > 0

    def list_recent(self, limit: int = 50, action_filter: str | None = None) -> list[dict[str, Any]]:
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.row_factory = sqlite3.Row
            if action_filter:
                rows = conn.execute(
                    "SELECT * FROM moderation_events WHERE action = ? ORDER BY timestamp DESC LIMIT ?",
                    (action_filter, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM moderation_events ORDER BY timestamp DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                {
                    "event_id": r["event_id"],
                    "timestamp": r["timestamp"],
                    "username": r["username"],
                    "channel": r["channel"],
                    "raw_text": r["raw_text"],
                    "normalized_text": r["normalized_text"],
                    "action": r["action"],
                    "triggered_labels": [x for x in r["triggered_labels"].split(",") if x],
                    "max_score": r["max_score"],
                    "latency_ms": r["latency_ms"],
                    "flood_detected": bool(r["flood_detected"]),
                    "human_status": r["human_status"],
                }
                for r in rows
            ]


class StreamModerationEngine:
    """Stateful stream moderator wrapping ML inference, flood tracking, and live KPIs."""

    def __init__(self, policy: PolicyConfig | None = None, audit_store: AuditStore | None = None) -> None:
        self.policy = policy or PolicyConfig()
        self.audit = audit_store or AuditStore()
        self._lock = threading.Lock()
        self._user_history: dict[str, deque[tuple[float, str]]] = defaultdict(deque)
        self._latencies: deque[float] = deque(maxlen=2000)
        self._message_timestamps: deque[float] = deque(maxlen=5000)
        self._total_processed = 0
        self._action_counts = {"ALLOW": 0, "FLAG_REVIEW": 0, "AUTO_BLOCK": 0}
        self._label_counts = {label: 0 for label in LABELS}
        self._flood_count = 0
        self._event_seq = 0
        self._recent_feed: deque[dict[str, Any]] = deque(maxlen=120)

    def evaluate(
        self,
        clf_output: ClassificationOutput,
        username: str = "anonymous",
        channel: str = "#general",
    ) -> dict[str, Any]:
        """Apply policy thresholds and sliding-window stream checks to a classified message."""
        now = time.time()
        norm_text = clf_output.normalized.normalized_text

        with self._lock:
            self._event_seq += 1
            event_id = f"evt_{int(now * 1000)}_{self._event_seq}"

            # Update per-user sliding window for spam burst / copypasta flood detection
            history = self._user_history[username]
            cutoff = now - self.policy.flood_window_sec
            while history and history[0][0] < cutoff:
                history.popleft()

            duplicate_hits = sum(1 for _, prev_txt in history if prev_txt == norm_text and norm_text)
            history.append((now, norm_text))
            burst_count = len(history)

            flood_detected = (
                burst_count >= self.policy.flood_max_messages
                or duplicate_hits >= self.policy.duplicate_threshold
            )

            probs = dict(clf_output.probabilities)
            if flood_detected:
                probs["spam"] = round(max(probs["spam"], 0.88), 4)

            triggered_block: list[str] = []
            triggered_flag: list[str] = []
            for label in LABELS:
                score = probs[label]
                if score >= self.policy.block_thresholds[label]:
                    triggered_block.append(label)
                elif score >= self.policy.flag_thresholds[label]:
                    triggered_flag.append(label)

            if triggered_block:
                action = "AUTO_BLOCK"
                triggered_labels = sorted(set(triggered_block + triggered_flag))
            elif triggered_flag:
                action = "FLAG_REVIEW"
                triggered_labels = triggered_flag
            else:
                action = "ALLOW"
                triggered_labels = []

            max_score = round(max(probs.values()), 4)

            # Update live telemetry
            self._total_processed += 1
            self._action_counts[action] += 1
            for lbl in triggered_labels:
                self._label_counts[lbl] += 1
            if flood_detected:
                self._flood_count += 1
            self._latencies.append(clf_output.latency_ms)
            self._message_timestamps.append(now)

            event = {
                "event_id": event_id,
                "timestamp": now,
                "username": username,
                "channel": channel,
                "raw_text": clf_output.raw_text,
                "normalized_text": norm_text,
                "probabilities": probs,
                "triggered_labels": triggered_labels,
                "action": action,
                "max_score": max_score,
                "latency_ms": clf_output.latency_ms,
                "flood_detected": flood_detected,
                "burst_count": burst_count,
                "signals": {
                    "caps_ratio": clf_output.normalized.caps_ratio,
                    "url_count": clf_output.normalized.url_count,
                    "mention_count": clf_output.normalized.mention_count,
                    "obfuscation_score": clf_output.normalized.obfuscation_score,
                    "had_invisible_chars": clf_output.normalized.had_invisible_chars,
                    "had_spaced_obfuscation": clf_output.normalized.had_spaced_obfuscation,
                },
                "attributions": clf_output.top_attributions,
                "human_status": "AUTO_RESOLVED" if action == "ALLOW" else "PENDING",
            }
            self._recent_feed.append(event)

        if action != "ALLOW":
            self.audit.record_event(event)

        return event

    def record_human_feedback(self, event_id: str, decision: str) -> bool:
        """Record human moderator review decision ('CONFIRMED_VIOLATION' | 'FALSE_POSITIVE')."""
        updated = self.audit.update_human_decision(event_id, decision)
        with self._lock:
            for item in self._recent_feed:
                if item["event_id"] == event_id:
                    item["human_status"] = decision
                    break
        return updated

    def get_metrics(self) -> dict[str, Any]:
        """Return live throughput, latency percentiles, and moderation counters."""
        now = time.time()
        with self._lock:
            lats = np.array(self._latencies) if self._latencies else np.array([0.0])
            recent_10s = sum(1 for ts in self._message_timestamps if ts >= now - 10.0)
            active_users = sum(
                1 for hist in self._user_history.values() if hist and hist[-1][0] >= now - 60.0
            )
            total = self._total_processed
            flagged_total = self._action_counts["FLAG_REVIEW"] + self._action_counts["AUTO_BLOCK"]
            return {
                "total_processed": total,
                "action_counts": dict(self._action_counts),
                "flagged_rate": round(flagged_total / max(total, 1), 4),
                "label_counts": dict(self._label_counts),
                "flood_events": self._flood_count,
                "active_stream_users": active_users,
                "throughput_msg_per_sec": round(recent_10s / 10.0, 2),
                "latency_ms": {
                    "avg": round(float(np.mean(lats)), 3),
                    "p50": round(float(np.percentile(lats, 50)), 3),
                    "p95": round(float(np.percentile(lats, 95)), 3),
                    "p99": round(float(np.percentile(lats, 99)), 3),
                },
                "policy": self.policy.to_dict(),
                "recent_events": list(self._recent_feed)[-40:],
            }
