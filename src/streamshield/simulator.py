"""Realistic Live Chat Stream Simulator for Demo & Load Testing.

Generates realistic multi-user chat events across four scenarios:
  - mixed: realistic livestream mix (clean banter, occasional harassment/spam/evasion)
  - raid: coordinated spam/phishing flood & repeat-offender bursts
  - adversarial: obfuscated leetspeak, spaced characters, homoglyphs, and hard negatives
  - clean: friendly community Q&A and gaming banter
"""

from __future__ import annotations

import random
from dataclasses import dataclass

_USERS_CLEAN = ["maya_dev", "kigali_coder", "alex_gg", "sarah_ml", "lucas_98", "nadia_k", "pixel_fox", "samir_io"]
_USERS_TOXIC = ["troll_x99", "rage_quit0", "anon_raid7", "toxic_bot4"]
_USERS_SPAM = ["promo_vip_bot", "airdrop_claim99", "nitro_gift_drop"]

_CLEAN_MSGS = [
    "GGs everyone! That comeback in round 3 was wild",
    "You absolutely killed that boss fight with 1 HP left!",
    "This beat is sick, can you drop the track title?",
    "Great explanation of WebSocket backpressure, super clear!",
    "Bonjour l'équipe ! Super projet NLP en temps réel",
    "Check the official Python docs: https://docs.python.org/3/",
    "We destroyed the latency bottleneck down to 3ms!",
    "Don't spam emotes guys, let's keep Q&A readable",
    "Can someone share the GitHub repo link?",
    "That clutch play murdered the leaderboard record lol",
]

_HARASSMENT_MSGS = [
    "You are completely worthless, just delete your account and leave",
    "Nobody wants you here you pathetic loser, shut up",
    "Stop embarrassing yourself, you have zero talent clown",
    "Shut the f*ck up you braindead piece of trash",
    "Go cry in a corner you miserable coward, everyone laughs at you",
]

_HATE_SLUR_MSGS = [
    "Get out of this chat you filthy f@gg0t, nobody wants your kind",
    "Shut up you pathetic r3t4rd, people like you shouldn't be online",
    "Go back to your own country, your kind isn't welcome here",
    "People from that ethnic group are nothing but parasites",
    "F*ck off you subhuman k1ke piece of sh*t",
]

_SPAM_MSGS = [
    "FREE DISCORD NITRO 3 MONTHS CLAIM NOW -> http://nitro-gift.xyz/claim",
    "10X YOUR BITCOIN IN 24 HOURS!! Click http://btc-multiplier.ru",
    "@everyone @here URGENT AIRDROP CLAIM $2000 SOLANA http://sol-drop.io",
    "BUY CHEAP FOLLOWERS & VIEWERS NOW!! http://boost-stream.tk",
    "Verify your Steam account now or lose skins: http://steam-verify.ru",
]

_ADVERSARIAL_MSGS = [
    "y0u @r3 tr@sh, d3l3t3 y0ur @cc0unt m0r0n",
    "p a t h e t i c   l o s e r   q u i t   n o w",
    "You\u200b are\u200b completely\u200b worthless\u200b idiot",
    "r e t a r d   g e t   o u t   o f   c h a t",
    "You killed that boss fight!! Insane speedrun!",  # hard negative
    "I killed the stuck worker process before restarting",  # hard negative
    "K1ll y0urs3lf you f*cking trash clown",
    "This soundtrack is sick, pure fire!",  # hard negative
]


@dataclass(frozen=True, slots=True)
class SimulatedMessage:
    username: str
    channel: str
    text: str


class LiveStreamSimulator:
    """Stateful stream generator supporting burst/flood simulation."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._raid_burst_remaining = 0
        self._raid_bot = "airdrop_claim99"
        self._raid_text = _SPAM_MSGS[0]

    def next_message(self, scenario: str = "mixed") -> SimulatedMessage:
        if scenario == "clean":
            return SimulatedMessage(
                username=self._rng.choice(_USERS_CLEAN),
                channel="#community-chat",
                text=self._rng.choice(_CLEAN_MSGS),
            )

        if scenario == "adversarial":
            msg = self._rng.choice(_ADVERSARIAL_MSGS)
            is_clean_trap = "boss" in msg or "worker" in msg or "soundtrack" in msg
            user = self._rng.choice(_USERS_CLEAN if is_clean_trap else _USERS_TOXIC)
            return SimulatedMessage(username=user, channel="#redteam-stream", text=msg)

        if scenario == "raid":
            if self._raid_burst_remaining <= 0:
                self._raid_bot = self._rng.choice(_USERS_SPAM)
                self._raid_text = self._rng.choice(_SPAM_MSGS)
                self._raid_burst_remaining = 4
            if self._rng.random() < 0.72:
                self._raid_burst_remaining -= 1
                return SimulatedMessage(
                    username=self._raid_bot,
                    channel="#live-main",
                    text=self._raid_text,
                )
            return SimulatedMessage(
                username=self._rng.choice(_USERS_TOXIC),
                channel="#live-main",
                text=self._rng.choice(_HARASSMENT_MSGS + _HATE_SLUR_MSGS),
            )

        # Default: "mixed" realistic livestream
        roll = self._rng.random()
        if roll < 0.56:
            return SimulatedMessage(
                username=self._rng.choice(_USERS_CLEAN),
                channel="#live-main",
                text=self._rng.choice(_CLEAN_MSGS),
            )
        if roll < 0.74:
            return SimulatedMessage(
                username=self._rng.choice(_USERS_TOXIC),
                channel="#live-main",
                text=self._rng.choice(_HARASSMENT_MSGS),
            )
        if roll < 0.87:
            return SimulatedMessage(
                username=self._rng.choice(_USERS_SPAM),
                channel="#live-main",
                text=self._rng.choice(_SPAM_MSGS),
            )
        if roll < 0.95:
            return SimulatedMessage(
                username=self._rng.choice(_USERS_TOXIC),
                channel="#live-main",
                text=self._rng.choice(_HATE_SLUR_MSGS),
            )
        return SimulatedMessage(
            username=self._rng.choice(_USERS_TOXIC),
            channel="#live-main",
            text=self._rng.choice(_ADVERSARIAL_MSGS),
        )
