"""StreamShield AI — Real-Time Toxic Comment & Hate Speech Moderator."""

from streamshield.normalizer import NormalizedResult, normalize_message

LABELS = ("harassment", "hate_speech_slurs", "spam", "severe_toxicity")

__all__ = ["LABELS", "NormalizedResult", "normalize_message"]
