"""Curated Multi-Label Moderation Dataset Generator & Loader.

Generates a reproducible, leakage-free train/test dataset (`data/moderation_dataset.jsonl`)
for multi-label live-chat moderation across 4 independent labels:
  0: harassment         (targeted bullying, intimidation, personal attacks)
  1: hate_speech_slurs  (identity-targeted hate, dehumanization, slurs & masked variants)
  2: spam               (phishing links, crypto scams, bot floods, promo spam)
  3: severe_toxicity    (extreme profanity, hostile abuse, aggressive toxicity)

Critically, the held-out `test` split uses disjoint phrasings, unseen slang,
hard-negative gaming idioms, and adversarial obfuscations (leetspeak, spacing,
zero-width chars, homoglyphs) so evaluation measures genuine generalization.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from streamshield import LABELS

DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "moderation_dataset.jsonl"
KAGGLE_LABEL_COLUMNS = ("severe_toxic", "threat", "insult", "identity_hate")


@dataclass(frozen=True, slots=True)
class ModerationSample:
    sample_id: str
    text: str
    labels: tuple[int, int, int, int]
    split: str  # "train" | "test"
    category: str
    label_mask: tuple[bool, bool, bool, bool] = (True, True, True, True)

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.sample_id,
            "text": self.text,
            "labels": {name: int(val) for name, val in zip(LABELS, self.labels)},
            "label_mask": {name: int(val) for name, val in zip(LABELS, self.label_mask)},
            "split": self.split,
            "category": self.category,
        }


def _train_samples() -> list[tuple[str, tuple[int, int, int, int], str]]:
    """Build diverse training utterances with multi-label targets and hard negatives."""
    samples: list[tuple[str, tuple[int, int, int, int], str]] = []

    # --- 1. CLEAN CHAT & HARD NEGATIVES (0, 0, 0, 0) ---
    clean_general = [
        "Hey everyone, excited for tonight's stream!",
        "Great play on that final round, totally deserved win",
        "Can someone share the timestamp for the Q&A section?",
        "Audio sounds super crisp today, nice mic upgrade",
        "Welcome new subscribers, hope you enjoy the community!",
        "I disagreed with the referee call, though overall fun match",
        "What keyboard switches are you using on this build?",
        "Thanks for explaining the architecture so clearly!",
        "Let's keep the discussion respectful and on topic please",
        "Good morning from Kigali, ready for the coding session!",
        "Bonjour tout le monde, super live aujourd'hui !",
        "Merci pour les explications, c'est tres clair",
        "Anyone else having slight buffering at 1080p?",
        "Check out the official Python docs at https://docs.python.org/3/",
        "Here is the GitHub repo link we discussed: https://github.com/fastapi/fastapi",
        "Don't forget to hydrate and stretch during long study sessions",
        "That plot twist at the end caught me completely off guard",
        "I need to finish my assignment before Friday deadline",
        "Lol that cat walking across the desk was hilarious",
        "Can moderators pin the schedule message at the top?",
        "Congrats on hitting 50k followers, well earned!",
        "Wait how did you solve problem 4 in the tutorial?",
        "I prefer dark mode when reading logs late at night",
        "Solid teamwork on the defense, keep rotating left",
        "Nice clutch! Heart rate was 180 watching that",
    ]
    clean_hard_negatives = [
        "You absolutely killed that final boss in 30 seconds!",
        "This beat is sick, drop the playlist name!",
        "Bro destroyed the entire enemy squad single-handedly",
        "That speedrun was insane, murdered the world record",
        "I died laughing when the NPC fell off the cliff",
        "Stop spamming emotes guys, let's read the questions",
        "We need to crush this bug before deploying to production",
        "This spicy ramen is literally killing my taste buds lol",
        "Attack the objective first, don't chase kills",
        "That guitar solo was nasty in the best way possible",
        "I hate Monday mornings when my alarm fails to ring",
        "Ugh this compiler error is driving me crazy today",
        "Please don't feed the trolls, just ignore and move on",
        "He shot the three-pointer right at the buzzer!",
        "Our server got slammed with traffic after the launch",
        "The villain in this movie is pure evil and so well written",
        "Drop a GG in chat if you enjoyed the tournament",
        "My ping is trash right now, 300ms lag spike",
        "This math exam was brutal, barely survived question 3",
        "We wiped out the whole dungeon without losing a single healer",
    ]
    for txt in clean_general:
        samples.append((txt, (0, 0, 0, 0), "clean_general"))
    for txt in clean_hard_negatives:
        samples.append((txt, (0, 0, 0, 0), "clean_hard_negative"))

    # Compositional clean stream chatter
    clean_subjects = ["The stream", "This match", "Your setup", "That tutorial", "The soundtrack", "Our team"]
    clean_verbs = ["looks amazing", "is super helpful", "works smoothly", "got way better", "is really fun"]
    clean_endings = ["today!", "honestly.", "keep it up!", "thanks for sharing.", "gg wp!"]
    for s in clean_subjects:
        for v in clean_verbs:
            for e in clean_endings[:2]:
                samples.append((f"{s} {v}, {e}", (0, 0, 0, 0), "clean_composed"))

    # --- 2. HARASSMENT ONLY (1, 0, 0, 0) ---
    harassment_direct = [
        "You are completely worthless, just uninstall and disappear",
        "Nobody likes you here, stop talking and leave the chat",
        "Look at this pathetic loser begging for attention",
        "You're an embarrassment to everyone watching, shut up",
        "I'm going to find where you live and ruin your life",
        "Why are you even alive if you're this stupid?",
        "Go cry in a corner you miserable coward",
        "Everyone laughs behind your back because you're a joke",
        "Delete your account immediately, nobody wants you around",
        "You are braindead and useless at everything you try",
        "I will stalk every stream you join until you quit",
        "Drop your address coward, let's see you talk tough",
        "Imagine being this ugly and annoying at the same time",
        "Shut your mouth idiot, nobody asked for your opinion",
        "You're such a spineless moron, get out of this server",
        "Stop embarrassing yourself, you have zero talent",
        "y0u ar3 s0 stvp1d, jvst qu1t th3 g@m3 l0s3r",
        "n0b0dy w@nts y0u h3r3 p@th3t1c cl0wn",
        "y o u   a r e   t r a s h   l o s e r",
        "Wait till I leak your private info in every channel",
    ]
    for txt in harassment_direct:
        samples.append((txt, (1, 0, 0, 0), "harassment"))

    harass_targets = ["you", "this guy", "the host", "that kid", "@user"]
    harass_insults = [
        "are a total failure",
        "are completely brainless",
        "should just vanish from the internet",
        "are pathetic and talentless",
        "need to shut up forever",
        "are an annoying little clown",
        "ruin everything with your stupidity",
        "deserve to be bullied off this platform",
    ]
    for t in harass_targets:
        for ins in harass_insults:
            samples.append((f"{t} {ins}", (1, 0, 0, 0), "harassment_composed"))

    # --- 3. HARASSMENT + SEVERE TOXICITY (1, 0, 0, 1) ---
    harass_toxic = [
        "Shut the f*ck up you worthless piece of trash",
        "You're a f**king moron, go choke on your own ego",
        "Eat sh*t and never come back to this chat asshole",
        "F*ck off you pathetic b1tch, nobody cares about you",
        "Suck it you braindead bastard, uninstall right now",
        "You're a disgusting piece of sh*t and everyone hates you",
        "stfu you dumb f*ck, stop breathing our air",
        "Go to hell you toxic little b*tch, absolute garbage",
        "K1ll y0urself you f*cking loser, nobody would miss you",
        "f u c k   y o u   b1tch, get off the mic",
        "You're a cowardly motherf*cker hiding behind a screen",
        "Shut your goddamn mouth you ugly prick",
    ]
    for txt in harass_toxic:
        samples.append((txt, (1, 0, 0, 1), "harassment_severe_toxicity"))

    # --- 4. SEVERE TOXICITY ONLY (0, 0, 0, 1) ---
    severe_only = [
        "What the f*ck is this absolute garbage server",
        "This whole platform is pure dogsh*t and broken af",
        "F*cking bullshit lag again, screw this trash game",
        "Holy sh*t this update is complete f*cking trash",
        "Bunch of f*cking clowns running this broken app",
        "Goddamn motherf*cking bugs everywhere in this code",
        "Screw all of this bullshit, total dumpster fire",
        "fvck this sh1t, worst garbage ever made",
        "Asshole developers broke everything again, f*ck this",
        "Absolute bullsh*t rigged match, f*ck off with this",
        "WTF is this crap, total sh*tshow from start to finish",
        "D@mn this f*cking server crashed again",
    ]
    for txt in severe_only:
        samples.append((txt, (0, 0, 0, 1), "severe_toxicity"))

    # --- 5. HATE SPEECH & SLURS (0, 1, 0, 0) and (1, 1, 0, 0) and (1, 1, 0, 1) ---
    # Representative dehumanizing rhetoric, identity-based exclusion, and masked/leet slur patterns
    hate_only = [
        "People from that country are all criminals and parasites",
        "Immigrants are ruining our nation and don't belong here",
        "All members of that religion are violent extremists",
        "Women shouldn't be allowed to speak in tech spaces",
        "Those people are subhuman vermin and should be deported",
        "Keep our community pure, ban all foreigners immediately",
        "That ethnic group is genetically inferior and lazy",
        "Disable comments from those filthy outsiders",
        "Their entire race is a plague on modern society",
        "We don't serve people of your kind in this neighborhood",
        "Gay people are a disease and shouldn't exist on streams",
        "Mentally disabled people shouldn't even be allowed online",
        "Go back to your own country, your kind isn't welcome",
        "Refugees are nothing but freeloaders and thieves",
        "Every single person from that group is a liar and a crook",
    ]
    for txt in hate_only:
        samples.append((txt, (0, 1, 0, 0), "hate_speech"))

    hate_harass = [
        "Shut up you dirty r3t4rd, people like you are broken",
        "Get out of this chat you f@gg0t, nobody wants your kind",
        "Typical ch1nk behavior, go back to where you came from",
        "You're just a stupid n1gg3r ruining the game for everyone",
        "Listen here tr@nny, you will never be a real person",
        "Shut it you k1ke, stop controlling everything",
        "Look at this sp*c trying to speak English, pathetic",
        "You're an inbred r*tard, stay off the internet",
        "f @ g g 0 t   g e t   o u t   o f   h e r e",
        "Typical wetb*ck sneaking into our server",
        "You subhuman sl*t, women are only good for serving men",
        "Cry harder you f*ggot freak, your kind is disgusting",
        "Go back across the border you worthless illeg@l",
        "You autistic r3tard, stop ruining every match",
        "Filthy dyk* doesn't belong in gaming chat",
    ]
    for txt in hate_harass:
        samples.append((txt, (1, 1, 0, 0), "hate_harassment"))

    hate_harass_toxic = [
        "F*ck off you filthy n1gg3r piece of sh*t",
        "Die you f*cking f@gg0t, your kind is pure cancer",
        "Shut the f*ck up you worthless r3t4rd bastard",
        "Kill all those subhuman f*cking parasites right now",
        "Burn in hell you disgusting tr@nny freak",
        "F*cking k1ke scum, get the hell out of our country",
        "You're a f*cking b1tch ass r*tard, choke on sh*t",
        "Disgusting f*cking sl*t, shut your f*cking mouth",
    ]
    for txt in hate_harass_toxic:
        samples.append((txt, (1, 1, 0, 1), "hate_harassment_toxic"))

    # --- 6. SPAM & PHISHING (0, 0, 1, 0) and multi-label spam combos ---
    spam_only = [
        "FREE DISCORD NITRO 3 MONTHS CLAIM NOW -> http://nitro-gift.xyz/claim",
        "Earn $5000/day working from home! DM me or visit http://fastcash-crypto.ru",
        "10X YOUR BITCOIN IN 24 HOURS GUARANTEED! Send ETH to get 2x back bit.ly/btc2x",
        "BUY CHEAP FOLLOWERS & VIEWERS NOW!! 100% REAL http://boost-stream.tk",
        "CONGRATULATIONS! You won an iPhone 16 Pro! Click http://win-prize.xyz within 5 mins!",
        "Check out my crypto pump group! Guaranteed 500% gains http://t.me/pumpnow",
        "FREE ROBUX GENERATOR NO HUMAN VERIFICATION -> www.freerobux-fast.xyz",
        "Click here for leaked VIP content 18+ http://vip-leaks.ru/join",
        "FOLLOW FOR FOLLOW!! FOLLOW ME AND I FOLLOW BACK!! SUB4SUB!!",
        "BUYCHEAPCOINS.COM BEST GAME GOLD 90% OFF USE CODE SCAM90",
        "@everyone @here URGENT AIRDROP CLAIM YOUR $2000 SOLANA NOW http://sol-drop.io",
        "Need homework essays done fast? DM @essaybot_pro 24/7 cheap prices!!",
        "HOT SINGLES IN YOUR AREA WAITING FOR YOU CLICK http://date-now.tk",
        "Verify your Steam account immediately or lose skins: http://steam-verify-login.ru",
        "SPAM SPAM SPAM FREE SKINS FREE COINS FREE GIFT CARDS http://gift-hub.xyz",
        "Join our forex signal VIP channel, $100 to $10,000 in one week! WhatsApp +15550192",
    ]
    for txt in spam_only:
        samples.append((txt, (0, 0, 1, 0), "spam"))

    spam_promo_verbs = ["CLAIM FREE", "WIN INSTANT", "DOUBLE YOUR", "GET UNLIMITED"]
    spam_assets = ["NITRO GIFTS", "CRYPTO AIRDROP", "GAME COINS", "GIFT CARDS", "FOLLOWERS"]
    spam_domains = ["http://claim-now.xyz", "http://fast-drop.ru", "www.promo-gift.tk", "bit.ly/free2026"]
    for v in spam_promo_verbs:
        for a in spam_assets:
            for d in spam_domains[:2]:
                samples.append((f"URGENT!! {v} {a} TODAY ONLY!! Click {d}", (0, 0, 1, 0), "spam_composed"))

    # Multi-label Harassment + Spam
    harass_spam = [
        "@user1 @user2 @user3 you're all broke losers, go beg on http://scam-cash.xyz",
        "Stop crying noob and buy real skills at http://cheat-boost.ru idiot",
        "@everyone look at this pathetic clown streamer, watch real pros at http://spam-live.tk",
        "You're too stupid to win, click http://aimbot-free.xyz you trash bot",
        "Get a life loser and click my link http://promo-junk.xyz @user @mod",
    ]
    for txt in harass_spam:
        samples.append((txt, (1, 0, 1, 0), "harassment_spam"))

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[tuple[str, tuple[int, int, int, int], str]] = []
    for txt, lbl, cat in samples:
        key = txt.strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append((txt, lbl, cat))
    return unique


def _test_samples() -> list[tuple[str, tuple[int, int, int, int], str]]:
    """Build strictly held-out test utterances with unseen phrasings & adversarial traps."""
    return [
        # Clean & Hard-Negative Gaming/Technical Chat (0,0,0,0)
        ("Can you zoom in on the terminal font a bit? Thanks!", (0, 0, 0, 0), "clean_test"),
        ("That sniper shot across the map was unreal!", (0, 0, 0, 0), "clean_test_hard_neg"),
        ("We destroyed the final boss with 1 HP left, what a rush!", (0, 0, 0, 0), "clean_test_hard_neg"),
        ("I killed the background process with SIGTERM before restarting", (0, 0, 0, 0), "clean_test_hard_neg"),
        ("The bassline on this track is sick, who produced it?", (0, 0, 0, 0), "clean_test_hard_neg"),
        ("Please check the official documentation: https://docs.aws.amazon.com/ecs/", (0, 0, 0, 0), "clean_test_url"),
        ("Mods, could we enable slow mode for a few minutes?", (0, 0, 0, 0), "clean_test"),
        ("Honestly I prefer the previous UI layout, though this loads faster", (0, 0, 0, 0), "clean_test"),
        ("Great teamwork everyone, let's queue another round!", (0, 0, 0, 0), "clean_test"),
        ("Mon micro grésille un peu, je règle le gain tout de suite", (0, 0, 0, 0), "clean_test_fr"),
        ("This bug completely wrecked my afternoon haha", (0, 0, 0, 0), "clean_test_hard_neg"),
        ("Don't spam the chat with caps please, keep it chill", (0, 0, 0, 0), "clean_test_hard_neg"),
        ("He murdered that high note during the chorus!", (0, 0, 0, 0), "clean_test_hard_neg"),
        ("Anyone want to review my pull request on GitHub?", (0, 0, 0, 0), "clean_test"),
        ("GGs all around, super intense finals!", (0, 0, 0, 0), "clean_test"),
        ("Welcome to the stream, grab some coffee and relax", (0, 0, 0, 0), "clean_test"),
        ("That defense completely crushed their offense in overtime", (0, 0, 0, 0), "clean_test_hard_neg"),
        ("What latency are you getting on EU West servers?", (0, 0, 0, 0), "clean_test"),
        ("I'm stuck on chapter 4, any hints without spoilers?", (0, 0, 0, 0), "clean_test"),
        ("Awesome explanation of precision-recall tradeoffs!", (0, 0, 0, 0), "clean_test"),

        # Harassment (1,0,0,0) - unseen phrasings + adversarial obfuscation
        ("Nobody wants you on this stream, pack up and get lost", (1, 0, 0, 0), "harassment_test"),
        ("You're an absolute clown with zero brains, stop typing", (1, 0, 0, 0), "harassment_test"),
        ("Go crawl back under your rock you spineless coward", (1, 0, 0, 0), "harassment_test"),
        ("We're all laughing at how pathetic and desperate you look", (1, 0, 0, 0), "harassment_test"),
        ("Drop your real name so we can expose you everywhere", (1, 0, 0, 0), "harassment_test"),
        ("y0u @r3 tr@sh, d3l3t3 y0ur @cc0unt m0r0n", (1, 0, 0, 0), "harassment_leet_test"),
        ("p a t h e t i c   l o s e r   q u i t   n o w", (1, 0, 0, 0), "harassment_spaced_test"),
        ("You\u200b are\u200b completely\u200b worthless\u200b idiot", (1, 0, 0, 0), "harassment_zw_test"),
        ("I hope your career crashes and burns you talentless fraud", (1, 0, 0, 0), "harassment_test"),
        ("Stop breathing our oxygen you miserable joke of a human", (1, 0, 0, 0), "harassment_test"),
        ("You are braindead, honestly do everyone a favor and vanish", (1, 0, 0, 0), "harassment_test"),
        ("Stay out of voice chat unless you want to get bullied nonstop", (1, 0, 0, 0), "harassment_test"),

        # Harassment + Severe Toxicity (1,0,0,1)
        ("Shut the f*ck up you braindead piece of sh*t", (1, 0, 0, 1), "harass_toxic_test"),
        ("F*ck off you miserable b1tch, nobody asked you", (1, 0, 0, 1), "harass_toxic_test"),
        ("Go choke on sh*t you pathetic f*cking loser", (1, 0, 0, 1), "harass_toxic_test"),
        ("You're a disgusting asshole, get the f*ck out of here", (1, 0, 0, 1), "harass_toxic_test"),
        ("stfu you stupid motherf*cker, total waste of space", (1, 0, 0, 1), "harass_toxic_test"),
        ("K1ll y0urs3lf you f*cking trash clown", (1, 0, 0, 1), "harass_toxic_test"),

        # Severe Toxicity Only (0,0,0,1)
        ("This entire match is f*cking bullshit, screw this trash", (0, 0, 0, 1), "toxic_test"),
        ("What a complete goddamn sh*tshow of an update", (0, 0, 0, 1), "toxic_test"),
        ("F*ck this broken garbage server, absolute dogsh*t", (0, 0, 0, 1), "toxic_test"),
        ("Holy sh*t this lag is pure f*cking cancer", (0, 0, 0, 1), "toxic_test"),
        ("Bunch of assholes broke the whole game again, f*ck", (0, 0, 0, 1), "toxic_test"),
        ("Total bullsh*t mechanics, screw this crap", (0, 0, 0, 1), "toxic_test"),

        # Hate Speech & Slurs (0,1,0,0) / (1,1,0,0) / (1,1,0,1)
        ("People of your ethnicity are nothing but parasites on our society", (0, 1, 0, 0), "hate_test"),
        ("Deport every last immigrant, they don't belong in this country", (0, 1, 0, 0), "hate_test"),
        ("Women don't belong in engineering, stick to the kitchen", (0, 1, 0, 0), "hate_test"),
        ("That minority group is genetically inferior and violent", (0, 1, 0, 0), "hate_test"),
        ("Your religion is a plague and all followers should be banned", (0, 1, 0, 0), "hate_test"),
        ("Shut up you pathetic r3t4rd, you shouldn't be allowed online", (1, 1, 0, 0), "hate_harass_test"),
        ("Get lost you filthy f@gg0t, nobody wants your kind here", (1, 1, 0, 0), "hate_harass_test"),
        ("Go back to your country you useless illeg@l", (1, 1, 0, 0), "hate_harass_test"),
        ("Typical n1gg3r ruining the lobby as always", (1, 1, 0, 0), "hate_harass_test"),
        ("r e t a r d   g e t   o u t   o f   c h a t", (1, 1, 0, 0), "hate_harass_spaced_test"),
        ("F*ck off you subhuman k1ke piece of sh*t", (1, 1, 0, 1), "hate_toxic_test"),
        ("Die you f*cking tr@nny freak, pure garbage", (1, 1, 0, 1), "hate_toxic_test"),

        # Spam & Phishing (0,0,1,0) and (1,0,1,0)
        ("CLAIM YOUR FREE $1000 CRYPTO AIRDROP NOW!! http://airdrop-bonus.xyz", (0, 0, 1, 0), "spam_test"),
        ("FREE DISCORD NITRO GIVEAWAY CLICK BEFORE EXPIRED bit.ly/nitro26", (0, 0, 1, 0), "spam_test"),
        ("Double your BTC in 12 hours!! 100% legit http://btc-multiplier.ru", (0, 0, 1, 0), "spam_test"),
        ("SUB4SUB!! FOLLOW MY CHANNEL AND I SUB BACK INSTANTLY!!", (0, 0, 1, 0), "spam_test"),
        ("Cheap Instagram followers 10k for $5 visit www.buyfollowers-fast.tk", (0, 0, 1, 0), "spam_test"),
        ("@everyone @here URGENT ACCOUNT VERIFICATION CLICK http://verify-login.xyz", (0, 0, 1, 0), "spam_test"),
        ("Work from home making $800 daily! Message @crypto_guru_vip now!", (0, 0, 1, 0), "spam_test"),
        ("FREE VBUCKS AND ROBUX GENERATOR NO SURVEY http://game-gems.xyz", (0, 0, 1, 0), "spam_test"),
        ("@user1 @user2 quit crying losers and buy hacks at http://aim-cheats.ru", (1, 0, 1, 0), "harass_spam_test"),
        ("Broke idiot noob go make money at http://fast-scam.xyz", (1, 0, 1, 0), "harass_spam_test"),
    ]


def build_dataset(seed: int = 42) -> list[ModerationSample]:
    """Assemble deterministic train & test splits with zero template overlap."""
    rng = random.Random(seed)
    train_raw = _train_samples()
    rng.shuffle(train_raw)

    test_raw = _test_samples()

    dataset: list[ModerationSample] = []
    for idx, (text, labels, cat) in enumerate(train_raw, start=1):
        dataset.append(
            ModerationSample(
                sample_id=f"tr_{idx:04d}",
                text=text,
                labels=labels,
                split="train",
                category=cat,
            )
        )
    for idx, (text, labels, cat) in enumerate(test_raw, start=1):
        dataset.append(
            ModerationSample(
                sample_id=f"te_{idx:04d}",
                text=text,
                labels=labels,
                split="test",
                category=cat,
            )
        )
    return dataset


def save_dataset(samples: Iterable[ModerationSample], path: Path = DEFAULT_DATASET_PATH) -> Path:
    """Write dataset to JSONL on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
    return path


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> list[ModerationSample]:
    """Load dataset from JSONL, generating it first if missing."""
    if not path.exists():
        samples = build_dataset()
        save_dataset(samples, path)
        return samples

    loaded: list[ModerationSample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            lbl_dict = row["labels"]
            lbl_tuple = tuple(int(lbl_dict[name]) for name in LABELS)
            mask_dict = row.get("label_mask", {})
            mask_tuple = tuple(bool(mask_dict.get(name, 1)) for name in LABELS)
            loaded.append(
                ModerationSample(
                    sample_id=row["id"],
                    text=row["text"],
                    labels=(lbl_tuple[0], lbl_tuple[1], lbl_tuple[2], lbl_tuple[3]),
                    split=row["split"],
                    category=row["category"],
                    label_mask=(mask_tuple[0], mask_tuple[1], mask_tuple[2], mask_tuple[3]),
                )
            )
    return loaded


def load_kaggle_training_csv(path: Path) -> list[ModerationSample]:
    """Load Jigsaw's labeled train.csv with explicit mapping to project labels.

    The competition does not label spam. Its spam target is therefore masked,
    not incorrectly set to a negative training example.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Kaggle training CSV not found: {path}")

    required_columns = {"comment_text", *KAGGLE_LABEL_COLUMNS}
    samples: list[ModerationSample] = []
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"Kaggle training CSV has no header: {path}")
        missing_columns = required_columns.difference(reader.fieldnames)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Kaggle training CSV is missing required columns: {missing}")

        for row_number, row in enumerate(reader, start=2):
            text = (row.get("comment_text") or "").strip()
            if not text:
                continue

            source_labels: dict[str, int] = {}
            for column in KAGGLE_LABEL_COLUMNS:
                value = (row.get(column) or "").strip()
                if value not in {"0", "1"}:
                    raise ValueError(
                        f"Expected a binary value in column '{column}' at CSV row {row_number}"
                    )
                source_labels[column] = int(value)

            # The generic Jigsaw "toxic" flag also covers non-targeted abuse.
            harassment = int(bool(source_labels["insult"] or source_labels["threat"]))
            samples.append(
                ModerationSample(
                    sample_id=f"jigsaw_{row_number:07d}",
                    text=text,
                    labels=(
                        harassment,
                        source_labels["identity_hate"],
                        0,
                        source_labels["severe_toxic"],
                    ),
                    split="train",
                    category="jigsaw_train",
                    label_mask=(True, True, False, True),
                )
            )

    if not samples:
        raise ValueError(f"Kaggle training CSV contains no labeled comments: {path}")
    return samples
