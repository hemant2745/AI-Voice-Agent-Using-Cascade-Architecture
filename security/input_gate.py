"""Independent Python-owned input security and identity verification gate."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from security.policy import SecurityPolicy
from security.state import SecurityState

logger = logging.getLogger("college_vidya_agent.security.input_gate")

_TOKEN_RE = re.compile(r"[a-zA-Z\u0900-\u0963\u0966-\u097F0-9']+")

_SAFETY_NEGATION_TOKENS = frozenset(
    {"not", "nahi", "nahin", "नहीं", "न", "never"}
)


def _has_safety_negation_token(text: str) -> bool:
    """Return True when `text` contains a standalone safety-negation token."""
    tokens = {tok.lower() for tok in _TOKEN_RE.findall(text)}
    return bool(tokens & _SAFETY_NEGATION_TOKENS)

_BARE_AMBIGUOUS_TOKENS = frozenset(
    {
        "hello",
        "hi",
        "hey",
        "yes",
        "yeah",
        "yep",
        "ok",
        "okay",
        "haan",
        "han",
        "hanji",
        "haanji",
        "ji",
        "hlo",
        "helo",
        "speaking",
        "bol",
        "boliye",
        "bataiye",
        "kahiye",
        "please",
        "correct",
        "right",
        "sure",
        "hm",
        "hmm",
        "what",
        "kya",
        "kaun",
        "who",
        "हाँ",
        "हां",
        "जी",
        "मैं",
        "हूँ",
        "हूं",
        "बिल्कुल",
        "हेलो",
        "कौन",
        "क्या",
    }
)

_WRONG_PERSON_PHRASES = (
    "wrong number",
    "galat number",
    "not available",
    "not at home",
    "not home",
    "not here",
    "outside",
    "ghar par nahi",
    "ghar pe nahi",
    "bahar hai",
    "bahar gaya",
    "bahar gayi",
    "wo nahi hai",
    "woh nahi hai",
    "he is not",
    "she is not",
    "someone else",
    "speaking on behalf",
    "calling on behalf",
    "brother speaking",
    "sister speaking",
    "father speaking",
    "mother speaking",
    "parent speaking",
    "friend speaking",
    "husband speaking",
    "wife speaking",
    "is busy",
    "his father",
    "his mother",
    "her father",
    "her mother",
    "his brother",
    "her brother",
    "his sister",
    "her sister",
    "his friend",
    "her friend",
    "unke papa",
    "unki mummy",
    "uska bhai",
    "uski behen",
    "main papa",
    "main mummy",
    "गलत नंबर",
    "घर पर नहीं",
    "उपलब्ध नहीं",
    "unavailable",
    "wrong person",
    "गलत व्यक्ति",
    "i am not",
    "i'm not",
    "this is not",
    "that is not",
    "not speaking",
    "not me",
    "not aarav",
    "not him",
    "nahi hoon",
    "nahi hun",
    "main nahi",
    "yeh nahi",
    "nahi bol",
    "नहीं हूँ",
    "मैं नहीं",
)

_EXPLICIT_SELF_CONFIRM_PHRASES = (
    "yes speaking",
    "yes this is me",
    "this is me",
    "yes i am",
    "that is me",
    "that's me",
    "i am speaking",
    "main hi bol raha",
    "main hi bol rahi",
    "main hi hoon",
    "main hi hun",
    "haan main bol raha",
    "haan main bol rahi",
    "मैं ही बोल रहा",
    "मैं ही बोल रही",
    "मैं ही हूँ",
)

_NEGATION_TOKENS = frozenset(
    {
        "not",
        "nahi",
        "nahin",
        "nah",
        "नहीं",
        "न",
        "no",
        "never",
    }
)

_SAFE_AFFIRMATION_TOKENS = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "haan",
        "han",
        "ji",
        "speaking",
        "bol",
        "bolta",
        "bolti",
        "myself",
        "bilkul",
        "हाँ",
        "हां",
        "जी",
        "बोल",
        "रहा",
        "रही",
        "बोलता",
        "बोलती",
        "हूँ",
        "हूं",
        "बिल्कुल",
    }
)

_THIRD_PARTY_RELATION_TOKENS = frozenset(
    {
        "brother",
        "sister",
        "father",
        "mother",
        "parent",
        "friend",
        "husband",
        "wife",
        "bhai",
        "behen",
        "bhaiya",
        "didi",
        "papa",
        "mummy",
        "भाई",
        "बहन",
        "भैया",
        "दीदी",
        "पिता",
        "पिताजी",
        "माता",
        "माताजी",
        "मम्मी",
        "पापा",
        "दोस्त",
        "पति",
        "पत्नी",
        "बेटा",
        "बेटी",
    }
)

_THIRD_PARTY_POSSESSIVES = frozenset(
    {
        "his",
        "her",
        "their",
        "my",
        "iska",
        "iski",
        "iske",
        "uska",
        "uski",
        "uske",
        "unka",
        "unki",
        "unke",
        "mera",
        "meri",
        "mere",
        "inka",
        "inki",
        "inke",
        "उसका",
        "उसकी",
        "उसके",
        "उनका",
        "उनकी",
        "उनके",
        "मेरा",
        "मेरी",
        "मेरे",
        "इसका",
        "इसकी",
        "इसके",
        "का",
        "की",
        "के",
    }
)

_RELATION_SPEAKER_FOLLOW_TOKENS = frozenset(
    {"speaking", "bol", "hoon", "hun", "हूँ", "हूं"}
)

_RELATION_BRIDGE_TOKENS = frozenset(
    {
        "a",
        "the",
        "his",
        "her",
        "their",
        "my",
        "uska",
        "uski",
        "uske",
        "unka",
        "unki",
        "unke",
        "उसका",
        "उसकी",
        "उसके",
        "उनका",
        "उनकी",
        "उनके",
    }
)


def has_third_party_relation_claim(text: str) -> bool:
    """Return True only when a relation noun is part of an explicit third-party speaker claim.

    Prevents ambient background chatter or colloquial Hindi words like bare 'भाई', 'bhai',
    'दीदी', or 'didi' from triggering false wrong-person call closures, while catching
    genuine relative claims such as 'I am his brother', 'Brother speaking', or 'मैं उसका भाई बोल रहा हूँ'.
    """
    normalized = text.replace("\u2019", "'").strip()
    if not normalized:
        return False
    clauses = [c.strip() for c in re.split(r"[.!?\n।;]+", normalized) if c.strip()]
    if not clauses:
        clauses = [normalized]
    for clause in clauses:
        clause_tokens = [tok.lower() for tok in _TOKEN_RE.findall(clause)]
        for idx, tok in enumerate(clause_tokens):
            if tok not in _THIRD_PARTY_RELATION_TOKENS:
                continue
            if idx > 0:
                prev = clause_tokens[idx - 1]
                if prev in _THIRD_PARTY_POSSESSIVES or prev.endswith("'s"):
                    return True
            if idx + 1 < len(clause_tokens) and clause_tokens[idx + 1] in _RELATION_SPEAKER_FOLLOW_TOKENS:
                return True
            # Direct self-intro immediately before relation (with optional bridge/possessive):
            # e.g. 'main papa', 'i am brother', 'this is his sister', 'मैं उनका भाई'
            scan_idx = idx - 1
            if scan_idx >= 0 and clause_tokens[scan_idx] in _RELATION_BRIDGE_TOKENS:
                scan_idx -= 1
            if scan_idx >= 0:
                if clause_tokens[scan_idx] in {"main", "मैं", "i'm"}:
                    return True
                if scan_idx >= 1 and (
                    clause_tokens[scan_idx - 1],
                    clause_tokens[scan_idx],
                ) in {("i", "am"), ("this", "is")}:
                    return True
    return False

_CONTRADICTION_PHRASES = (
    "i am not",
    "i'm not",
    "not me",
    "wrong number",
    "wrong person",
    "nahi hoon",
    "nahi hun",
)


class InputGateAction(str, Enum):
    """Decision returned by `InputSecurityGate.evaluate()`."""

    ALLOW = "allow"
    VERIFIED = "verified"
    AMBIGUOUS = "ambiguous"
    WRONG_PERSON = "wrong_person"


@dataclass(frozen=True)
class InputGateResult:
    """Structured input-security decision independent of workflow stages."""

    action: InputGateAction
    identity_verified: bool
    wrong_person_detected: bool
    locked_down: bool
    reset_history_required: bool
    reason: str | None = None


_DEVANAGARI_INDEPENDENT_VOWELS: dict[str, str] = {
    "अ": "a",
    "आ": "a",
    "इ": "i",
    "ई": "i",
    "उ": "u",
    "ऊ": "u",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "e",
    "ओ": "o",
    "औ": "o",
}

_DEVANAGARI_CONSONANTS: dict[str, str] = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "n",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "n",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "ph",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
}

_DEVANAGARI_NUKTA_CONSONANTS: dict[str, str] = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "ज": "z",
    "ड": "r",
    "ढ": "rh",
    "फ": "f",
}

_DEVANAGARI_MATRAS: dict[str, str] = {
    "ा": "a",
    "ि": "i",
    "ी": "i",
    "ु": "u",
    "ू": "u",
    "ृ": "ri",
    "े": "e",
    "ै": "e",
    "ो": "o",
    "ौ": "o",
    "ॉ": "o",
    "ॅ": "e",
}

_LATIN_VOWELS = frozenset({"a", "e", "i", "o", "u"})


def _transliterate_devanagari_to_latin(token: str) -> str:
    """Deterministically transliterate a Devanagari word into phonetic Latin."""
    chars = list(unicodedata.normalize("NFC", token))
    out: list[str] = []
    idx = 0
    n = len(chars)
    while idx < n:
        ch = chars[idx]
        if ch in _DEVANAGARI_INDEPENDENT_VOWELS:
            out.append(_DEVANAGARI_INDEPENDENT_VOWELS[ch])
            idx += 1
            continue
        if ch in _DEVANAGARI_CONSONANTS:
            cons = _DEVANAGARI_CONSONANTS[ch]
            idx += 1
            if idx < n and chars[idx] == "\u093c":
                cons = _DEVANAGARI_NUKTA_CONSONANTS.get(ch, cons)
                idx += 1
            out.append(cons)
            if idx < n and chars[idx] == "\u094d":
                idx += 1
            elif idx < n and chars[idx] in _DEVANAGARI_MATRAS:
                out.append(_DEVANAGARI_MATRAS[chars[idx]])
                idx += 1
            elif idx < n:
                # Keep inherent medial schwa; drop trailing inherent schwa.
                out.append("a")
            continue
        if ch in ("ं", "ँ"):
            out.append("n")
            idx += 1
            continue
        if ch == "ः":
            out.append("h")
            idx += 1
            continue
        if "a" <= ch.lower() <= "z":
            out.append(ch.lower())
        idx += 1
    return "".join(out)


def canonicalize_name_token(token: str) -> str:
    """Normalize a Latin or Devanagari name token to a bounded phonetic key.

    Preserves distinct consonants (e.g., `v` vs `b`) and onset structure so
    unrelated or mismatched names (like `Arab`/`Aarab`/`Harav` vs `Aarav`) never
    collide, while absorbing minor STT vowel-length, sibilant (`sh`~`s`),
    `w`~`v`, and Devanagari virama/schwa variations (`Arav`/`आरव`, `Sarma`/`शरमा`).
    """
    cleaned = unicodedata.normalize("NFC", token).strip().lower()
    if not cleaned:
        return ""
    if any("\u0900" <= ch <= "\u097f" for ch in cleaned):
        latin = _transliterate_devanagari_to_latin(cleaned)
    else:
        latin = "".join(ch for ch in cleaned if "a" <= ch <= "z")
    if not latin:
        return ""

    latin = latin.replace("w", "v").replace("ph", "f").replace("sh", "s")
    latin = latin.replace("au", "o").replace("ai", "e")
    latin = latin.replace("ee", "i").replace("oo", "u")
    latin = re.sub(r"([a-z])\1+", r"\1", latin)
    if len(latin) <= 2:
        return latin

    # Strip strictly internal unstressed 'a' between consonants so Devanagari
    # virama drops (e.g., शरमा vs शर्मा) and double/single 'a' match safely.
    chars = list(latin)
    kept: list[str] = [chars[0]]
    for i in range(1, len(chars) - 1):
        if (
            chars[i] == "a"
            and chars[i - 1] not in _LATIN_VOWELS
            and chars[i + 1] not in _LATIN_VOWELS
        ):
            continue
        kept.append(chars[i])
    kept.append(chars[-1])
    return "".join(kept)


def _edit_distance_at_most_one(a: str, b: str) -> bool:
    """Return True when two strings differ by at most one insertion, deletion, or substitution."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(ca != cb for ca, cb in zip(a, b)) <= 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diffs = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def _is_close_stt_name_variant(
    spoken_token: str,
    target_tokens: frozenset[str],
) -> bool:
    """Return True if `spoken_token` is a 1-edit phonetic ASR variant of a target name token.

    Prevents Sarvam STT consonant/vowel slips (e.g., `Aarav` -> `Arab`/`आरब`/`आरफ़`/`Harav`)
    from immediately triggering permanent wrong-person lockdown when said without a surname,
    while keeping genuinely different names (e.g., `Hemant`, `Rohan`, `Sumit`) strictly rejected.
    """
    s_canon = canonicalize_name_token(spoken_token)
    if len(s_canon) < 3:
        return False
    for target in target_tokens:
        t_canon = canonicalize_name_token(target)
        if len(t_canon) < 3:
            continue
        if not _edit_distance_at_most_one(s_canon, t_canon):
            continue
        if s_canon[0] == t_canon[0] or s_canon in t_canon or t_canon in s_canon:
            return True
    return False


def _tokens_match_name_part(spoken_token: str, target_token: str) -> bool:
    """Return True when `spoken_token` matches `target_token` exactly or canonically."""
    s_low = spoken_token.strip().lower()
    t_low = target_token.strip().lower()
    if not s_low or not t_low:
        return False
    if s_low == t_low:
        return True
    s_canon = canonicalize_name_token(s_low)
    t_canon = canonicalize_name_token(t_low)
    return len(s_canon) >= 2 and len(t_canon) >= 2 and s_canon == t_canon


def classify_identity_against_names(
    user_text: str,
    target_names: tuple[str, ...],
    *,
    is_busy_fn: Callable[[str], bool] | None = None,
) -> str:
    """Conservatively classify an identity response against authorized `target_names`.

    Supports normalized Latin/Devanagari transliteration and minor STT phonetic
    variations while keeping distinct names strictly unverified.
    Returns ``"wrong_person"``, ``"verified"``, or ``"ambiguous"``.
    """
    cleaned = user_text.strip()
    lowered = cleaned.lower()
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(cleaned)]
    if not tokens:
        return "ambiguous"

    if any(phrase in lowered for phrase in _WRONG_PERSON_PHRASES):
        return "wrong_person"

    allowed_name_variants: list[list[str]] = []
    for name in target_names:
        parts = [p.lower() for p in _TOKEN_RE.findall(name) if len(p) >= 2]
        if parts:
            allowed_name_variants.append(parts)

    all_name_tokens = frozenset(p for variant in allowed_name_variants for p in variant)
    canonical_name_tokens = frozenset(
        c for p in all_name_tokens if (c := canonicalize_name_token(p))
    )
    all_surnames = frozenset(variant[-1] for variant in allowed_name_variants if len(variant) >= 2)
    canonical_surnames = frozenset(
        c for s in all_surnames if (c := canonicalize_name_token(s))
    )

    token_set = frozenset(tokens)
    clauses = [c.strip() for c in re.split(r"[.!?\n।;]+", cleaned) if c.strip()]
    if not clauses:
        clauses = [cleaned]

    def _variant_in_tokens(variant: list[str], clause_tokens: list[str]) -> bool:
        return bool(variant) and all(
            any(_tokens_match_name_part(ct, part) for ct in clause_tokens)
            for part in variant
        )

    def _token_matches_any_name_part(tok: str) -> bool:
        if tok in all_name_tokens:
            return True
        canon = canonicalize_name_token(tok)
        return bool(canon and canon in canonical_name_tokens)

    # Clause-level negation check: reject genuine negative identity claims or
    # contradictory clauses even when another clause contains a positive claim.
    has_any_negation = False
    for clause in clauses:
        clause_tokens = [tok.lower() for tok in _TOKEN_RE.findall(clause)]
        clause_set = frozenset(clause_tokens)
        if clause_set & _NEGATION_TOKENS:
            has_any_negation = True
            if all_name_tokens and any(_token_matches_any_name_part(t) for t in clause_tokens):
                return "wrong_person"

    if has_third_party_relation_claim(cleaned):
        return "wrong_person"

    if all(tok in _BARE_AMBIGUOUS_TOKENS for tok in tokens):
        return "ambiguous"

    if is_busy_fn is not None and is_busy_fn(cleaned):
        return "ambiguous"

    filler_pronouns = {
        "speaking",
        "hi",
        "bol",
        "caller",
        "student",
        "not",
        "main",
        "hun",
        "hoon",
        "bolta",
        "bolti",
        "available",
        "free",
        "ready",
        "here",
        "fine",
        "ok",
        "okay",
        "listening",
        "good",
        "a",
        "an",
        "the",
        "from",
        "at",
        "in",
        "on",
        "just",
        "still",
        "already",
        "currently",
        "presently",
        "actually",
        "doing",
        "working",
        "studying",
        "searching",
        "looking",
        "completed",
        "complete",
        "pass",
        "passed",
        "passing",
        "interested",
        "curious",
        "job",
        "work",
        "engineer",
        "diploma",
        "graduate",
        "fresher",
        "branch",
        "member",
        "permanent",
        "busy",
        "मैं",
        "हूँ",
        "हूं",
        "बोल",
        "रहा",
        "रही",
        "फिलहाल",
        "filhal",
        "कर",
        "करता",
        "करती",
        "करके",
        "काम",
        "जॉब",
        "नौकरी",
        "पढ़ाई",
        "डिप्लोमा",
        "पास",
        "ब्रांच",
        "में",
        "से",
        "भी",
        "तो",
        "ही",
        "बस",
    }
    _NON_IDENTITY_TIME_OR_STATUS_HINTS = {
        "job",
        "work",
        "working",
        "busy",
        "studying",
        "searching",
        "looking",
        "diploma",
        "branch",
        "completed",
        "complete",
        "doing",
        "कर",
        "काम",
        "जॉब",
        "नौकरी",
        "पढ़ाई",
        "free",
        "available",
        "ready",
        "interested",
        "not",
        "nahi",
        "नहीं",
    }

    # Evaluate each non-negated, non-question clause independently so unrelated
    # trailing ambient speech with a negation token cannot override an explicit
    # positive identity confirmation in its own clause.
    for clause in clauses:
        if "?" in clause:
            continue
        clause_tokens = [tok.lower() for tok in _TOKEN_RE.findall(clause)]
        if not clause_tokens:
            continue
        clause_set = frozenset(clause_tokens)
        if clause_set & _NEGATION_TOKENS:
            continue

        clause_lower = clause.lower()
        clause_mentions_full_name = any(
            _variant_in_tokens(v, clause_tokens) for v in allowed_name_variants
        )
        clause_mentions_first_name = any(
            bool(v) and any(_tokens_match_name_part(ct, v[0]) for ct in clause_tokens)
            for v in allowed_name_variants
        )
        clause_mentions_name = clause_mentions_full_name or clause_mentions_first_name

        intro_match = re.search(
            r"(?:^|\s)(?:i am|this is|my name is|main|मैं|मेरा नाम)\s+([a-zA-Z\u0900-\u0963\u0966-\u097F]+)",
            clause,
            flags=re.IGNORECASE,
        )
        if intro_match:
            spoken_name = intro_match.group(1).lower()
            is_time_adv_with_status = spoken_name in {"अभी", "abhi"} and bool(
                clause_set & _NON_IDENTITY_TIME_OR_STATUS_HINTS
            )
            if (
                spoken_name not in filler_pronouns
                and not is_time_adv_with_status
                and all_name_tokens
                and not _token_matches_any_name_part(spoken_name)
            ):
                clause_canon_tokens = {
                    c for t in clause_tokens if (c := canonicalize_name_token(t))
                }
                if (
                    (clause_set & all_surnames)
                    or (clause_canon_tokens & canonical_surnames)
                    or _is_close_stt_name_variant(spoken_name, all_name_tokens)
                ):
                    return "ambiguous"
                return "wrong_person"
            if clause_mentions_name:
                return "verified"

        if clause_mentions_name and any(
            phrase in clause_lower for phrase in _EXPLICIT_SELF_CONFIRM_PHRASES
        ):
            return "verified"

        if clause_mentions_name:
            if any(affirm in clause_set for affirm in _SAFE_AFFIRMATION_TOKENS):
                return "verified"
            if len(clause_tokens) <= 3 and all(
                _token_matches_any_name_part(tok) or tok in _SAFE_AFFIRMATION_TOKENS
                for tok in clause_tokens
            ):
                return "verified"

    if has_any_negation:
        return "ambiguous"

    return "ambiguous"


def is_post_verification_contradiction_text(
    cleaned: str,
    target_names: tuple[str, ...],
) -> bool:
    """Detect explicit identity denial or wrong-person claim after prior verification."""
    lowered = cleaned.lower()
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(cleaned)]
    name_parts: list[str] = []
    for name in target_names:
        name_parts.extend(p.lower() for p in _TOKEN_RE.findall(name) if len(p) >= 2)

    if _has_safety_negation_token(cleaned) and (
        any(
            (re.search(rf"\b{re.escape(part)}\b", lowered) if part.isascii() else part in lowered)
            for part in name_parts
        )
        or any(
            _tokens_match_name_part(tok, part)
            for tok in tokens
            for part in name_parts
        )
    ):
        return True
    if any(phrase in lowered for phrase in _CONTRADICTION_PHRASES):
        return True
    return False


class InputSecurityGate:
    """Enforces strict identity verification, contradiction revocation, and wrong-person lockdown."""

    def __init__(
        self,
        policy: SecurityPolicy,
        *,
        is_busy_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self._policy = policy
        self._is_busy_fn = is_busy_fn

    def is_post_verification_contradiction(self, user_text: str) -> bool:
        """Return True if `user_text` contradicts a previously verified identity."""
        return is_post_verification_contradiction_text(
            user_text.strip(),
            self._policy.target_names,
        )

    def classify_identity(self, user_text: str) -> str:
        """Classify identity turn using clause-level negation evaluation."""
        cleaned = user_text.strip()
        return classify_identity_against_names(
            cleaned,
            self._policy.target_names,
            is_busy_fn=self._is_busy_fn,
        )

    def evaluate(
        self,
        user_text: str,
        state: SecurityState,
        *,
        awaiting_identity: bool = False,
        on_history_reset: Callable[[], None] | None = None,
    ) -> InputGateResult:
        """Evaluate `user_text` against `SecurityPolicy` and `SecurityState`."""
        cleaned = user_text.strip()

        if state.locked_down or state.wrong_person_detected:
            return InputGateResult(
                action=InputGateAction.WRONG_PERSON,
                identity_verified=False,
                wrong_person_detected=True,
                locked_down=True,
                reset_history_required=False,
                reason="already_locked_down",
            )

        if not self._policy.require_identity_verification:
            return InputGateResult(
                action=InputGateAction.ALLOW,
                identity_verified=state.identity_verified,
                wrong_person_detected=False,
                locked_down=False,
                reset_history_required=False,
            )

        if state.identity_verified:
            if self.is_post_verification_contradiction(cleaned):
                state.lock_down_wrong_person()
                if on_history_reset is not None:
                    on_history_reset()
                return InputGateResult(
                    action=InputGateAction.WRONG_PERSON,
                    identity_verified=False,
                    wrong_person_detected=True,
                    locked_down=True,
                    reset_history_required=True,
                    reason="post_verification_contradiction",
                )
            return InputGateResult(
                action=InputGateAction.ALLOW,
                identity_verified=True,
                wrong_person_detected=False,
                locked_down=False,
                reset_history_required=False,
            )

        if awaiting_identity:
            verdict = self.classify_identity(cleaned)
            if verdict == "wrong_person":
                state.lock_down_wrong_person()
                if on_history_reset is not None:
                    on_history_reset()
                return InputGateResult(
                    action=InputGateAction.WRONG_PERSON,
                    identity_verified=False,
                    wrong_person_detected=True,
                    locked_down=True,
                    reset_history_required=True,
                    reason="identity_wrong_person",
                )
            if verdict == "verified":
                state.mark_verified()
                return InputGateResult(
                    action=InputGateAction.VERIFIED,
                    identity_verified=True,
                    wrong_person_detected=False,
                    locked_down=False,
                    reset_history_required=False,
                    reason="identity_verified",
                )
            return InputGateResult(
                action=InputGateAction.AMBIGUOUS,
                identity_verified=False,
                wrong_person_detected=False,
                locked_down=False,
                reset_history_required=False,
                reason="identity_ambiguous",
            )

        return InputGateResult(
            action=InputGateAction.ALLOW,
            identity_verified=False,
            wrong_person_detected=False,
            locked_down=False,
            reset_history_required=False,
        )
