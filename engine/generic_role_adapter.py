"""Config-driven TurnRoleAdapter with Python-enforced identity gate and `close_on` closure."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from engine.agent_config import format_opening_greeting
from engine.conversation_engine import PreparedTurn, guard_template_placeholders
from security import (
    InputGateAction,
    InputGateResult,
    InputSecurityGate,
    OutputGateResult,
    OutputSecurityGate,
    SecurityPolicy,
    SecurityState,
)
from security.input_gate import has_third_party_relation_claim
from workflows.stages import resolve_turn_language

_DEFAULT_WRONG_PERSON_REPLY = (
    "कोई बात नहीं। असुविधा के लिए क्षमा कीजिए। धन्यवाद।"
)

_NAME_CONTEXT_KEYS = frozenset({"student_name", "full_name"})

_FIELD_DISPLAY_LABELS: dict[str, str] = {
    "student_name": "Student Name",
    "full_name": "Student Name",
    "course_name": "Enquired Course",
    "assigned_counselor_name": "Assigned Counsellor",
    "due_amount": "Due Amount",
}

_COUNSELLOR_OR_INFO_PATTERNS = (
    "counsellor",
    "counselor",
    "senior",
    "call back",
    "callback",
    "explain",
    "details",
    "more info",
    "information",
    "काउंसलर",
    "बात करनी",
    "जानकारी",
    "समझा",
    "कॉल बैक",
)

_UNSURE_PATTERNS = (
    "not sure",
    "unsure",
    "maybe",
    "think about",
    "let me think",
    "confused",
    "don't understand",
    "did not understand",
    "didn't understand",
    "samajh nahi",
    "पता नहीं",
    "सोचकर",
    "सोच के",
    "शायद",
    "पक्का नहीं",
    "समझ नहीं आया",
    "समझ नहीं",
)

_POSITIVE_INTEREST_PATTERNS = (
    "i am interested",
    "i'm interested",
    "yes interested",
    "interested hoon",
    "interested hu",
    "interested हूँ",
    "रुचि है",
    "dilchaspi",
)

_EXPLICIT_DECLINE_PATTERNS = (
    "not interested",
    "no interest",
    "don't want",
    "do not want",
    "dont want",
    "not looking for",
    "already enrolled",
    "already joined",
    "no thanks",
    "no thank you",
    "please cancel",
    "interested nahi",
    "interest nahi",
    "interested नहीं",
    "interest नहीं",
    "ruchi nahi",
    "रुचि नहीं",
    "कोई रुचि नहीं",
    "नहीं चाहिए",
    "nahi chahiye",
    "मुझे नहीं करना",
    "nahi karna",
    "मन नहीं",
    "जरूरत नहीं",
    "ज़रूरत नहीं",
    "not needed",
    "don't need",
    "do not need",
)

_STANDALONE_NO_RE = re.compile(
    r"^(?:no|nope|nah|nahi|nahin|नहीं|जी नहीं)(?:[\s,.।!]*)$",
    re.IGNORECASE,
)

_IDENTITY_CONFIRM_RE = re.compile(
    r"\b(?:yes|yeah|yep|speaking|haan|han|ji|main|bol raha|bol rahi|this is)\b|"
    r"(?:हाँ|हां|जी|मैं|बोल रहा|बोल रही)",
    re.IGNORECASE,
)


_EXPLICIT_WRONG_PERSON_IDENTITY_HINTS = (
    "not me",
    "this is not",
    "wrong number",
    "wrong person",
    "galat number",
    "गलत नंबर",
    "गलत व्यक्ति",
    "not available",
    "unavailable",
    "not at home",
    "not home",
    "ghar par nahi",
    "ghar pe nahi",
    "घर पर नहीं",
    "उपलब्ध नहीं",
    "bahar hai",
    "bahar gaya",
    "bahar gayi",
    "brother speaking",
    "sister speaking",
    "father speaking",
    "mother speaking",
    "parent speaking",
    "husband speaking",
    "wife speaking",
    "friend speaking",
    "his brother",
    "her brother",
    "his sister",
    "her sister",
    "his father",
    "her father",
    "his mother",
    "her mother",
    "uska bhai",
    "unka bhai",
    "uski behen",
    "unki behen",
    "unke papa",
    "unki mummy",
    "उसका भाई",
    "उनका भाई",
    "उसकी बहन",
    "उनकी बहन",
    "उनके पापा",
    "उनकी मम्मी",
    "का भाई",
    "की बहन",
)


_POST_VERIFICATION_WRONG_PERSON_HINTS = (
    "not me",
    "this is not",
    "wrong number",
    "wrong person",
    "galat number",
    "गलत नंबर",
    "गलत व्यक्ति",
    "not available",
    "unavailable",
    "not at home",
    "not home",
    "ghar par nahi",
    "ghar pe nahi",
    "घर पर नहीं",
    "उपलब्ध नहीं",
    "bahar hai",
    "bahar gaya",
    "bahar gayi",
    "woh nahi",
    "wo nahi",
    "वह नहीं",
    "वो नहीं",
    "his brother",
    "her brother",
    "his sister",
    "her sister",
    "his father",
    "her father",
    "his mother",
    "her mother",
    "his parent",
    "her parent",
    "his friend",
    "her friend",
    "brother speaking",
    "sister speaking",
    "father speaking",
    "mother speaking",
    "parent speaking",
    "husband speaking",
    "wife speaking",
    "friend speaking",
    "speaking on behalf",
    "calling on behalf",
    "uska bhai",
    "unka bhai",
    "uski behen",
    "unki behen",
    "unke papa",
    "unki mummy",
    "उसका भाई",
    "उनका भाई",
    "उसकी बहन",
    "उनकी बहन",
    "उनके पापा",
    "उनकी मम्मी",
    "का भाई",
    "की बहन",
)


def _contains_any(lowered: str, patterns: tuple[str, ...]) -> bool:
    return any(pattern in lowered for pattern in patterns)


def format_context_field_label(field_name: str) -> str:
    """Return a clean human-readable label for a declared `context_fields` entry."""
    if field_name in _FIELD_DISPLAY_LABELS:
        return _FIELD_DISPLAY_LABELS[field_name]
    parts = [part for part in field_name.strip().split("_") if part]
    return " ".join(part.capitalize() for part in parts) if parts else field_name


_DECLINE_PIVOT_RE = re.compile(
    r"(?:\b(?:but|however|except|lekin|par|magar)\b|लेकिन|मगर)",
    re.IGNORECASE,
)


def classify_user_close_intent(
    user_text: str,
    *,
    stage: str,
    allow_standalone_no: bool = True,
) -> str:
    """Classify user utterance deterministically across Hindi, Hinglish, and English."""
    cleaned = user_text.strip()
    lowered = cleaned.lower()

    if _contains_any(lowered, _COUNSELLOR_OR_INFO_PATTERNS):
        return "counsellor_requested"
    if _contains_any(lowered, _UNSURE_PATTERNS):
        return "unsure"
    if _contains_any(lowered, _EXPLICIT_DECLINE_PATTERNS):
        # Topic-scoped declines paired with a question or contrast pivot (e.g.
        # "not interested in that group, but what about fees") must stay open.
        if _looks_like_question(cleaned) or _DECLINE_PIVOT_RE.search(cleaned) is not None:
            return "continue"
        return "not_interested"
    if allow_standalone_no and stage != "identity_check" and _STANDALONE_NO_RE.match(cleaned):
        return "not_interested"
    if _contains_any(lowered, _POSITIVE_INTEREST_PATTERNS):
        return "interested"
    if stage == "identity_check" and _IDENTITY_CONFIRM_RE.search(cleaned):
        return "identity_confirmed"
    return "continue"


def _extract_target_names(
    context_data: Mapping[str, Any],
    context_fields: Sequence[str],
) -> tuple[str, ...]:
    """Extract student target names from authorized `context_data`."""
    allowed = set(context_fields)
    names: list[str] = []
    for key in ("student_name", "full_name"):
        if allowed and key not in allowed:
            continue
        raw = context_data.get(key)
        if isinstance(raw, str) and raw.strip():
            cleaned = raw.strip()
            if cleaned not in names:
                names.append(cleaned)
    return tuple(names)


def _collect_protected_context_values(
    context_data: Mapping[str, Any],
    context_fields: Sequence[str],
) -> tuple[str, ...]:
    """Collect non-name context values that must stay hidden before identity verification."""
    protected: list[str] = []
    candidate_keys = list(dict.fromkeys([
        *context_fields,
        "phone_number",
        "registered_phone",
        "email",
        "registered_email",
        "telegram_invite_link",
    ]))
    for field_name in candidate_keys:
        if field_name in _NAME_CONTEXT_KEYS:
            continue
        raw = context_data.get(field_name)
        if isinstance(raw, bool) or raw is None:
            continue
        if isinstance(raw, (str, int, float)):
            cleaned = str(raw).strip()
            if cleaned and cleaned not in protected:
                protected.append(cleaned)
    return tuple(protected)


def _collect_never_disclose_context_values(
    context_data: Mapping[str, Any],
) -> tuple[str, ...]:
    """Collect invite links/URLs that must NEVER be spoken by TTS even after verification."""
    never: list[str] = []
    for k, raw in context_data.items():
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if not cleaned:
            continue
        lower_k = str(k).lower()
        lower_v = cleaned.lower()
        is_url_field = (
            lower_k == "telegram_invite_link"
            or lower_k.endswith("_link")
            or lower_k.endswith("_url")
            or "http://" in lower_v
            or "https://" in lower_v
            or "t.me/" in lower_v
        )
        if is_url_field and cleaned not in never:
            never.append(cleaned)
    return tuple(never)


_PURE_PERMISSION_REPLY_RE = re.compile(
    r"^(?:"
    r"yes|yeah|yep|ok|okay|sure|fine|go ahead|please|tell me|"
    r"haan|han|haanji|hanji|haan\s+ji|han\s+ji|"
    r"ji|ji\s+haan|ji\s+han|ji\s+bataiye|ji\s+boliye|ji\s+kahiye|"
    r"batao|bataiye|bolo|boliye|kahiye|chaliye|aage\s+boliye|"
    r"haan\s+bolo|haan\s+boliye|haan\s+batao|haan\s+bataiye|"
    r"haan\s+ho\s+sakti\s+hai(?:\s+batao|\s+bataiye|\s+boliye)?|"
    r"ho\s+sakti\s+hai(?:\s+batao|\s+bataiye|\s+boliye)?|"
    r"हाँ|हां|हाँ\s+जी|हां\s+जी|जी|जी\s+हाँ|जी\s+हां|"
    r"जी\s+बताइए|जी\s+बोलिए|जी\s+कहिए|बताइए|बताओ|बोलिए|बोलो|कहिए|चलिए|"
    r"हाँ\s+बताइए|हाँ\s+बताओ|हाँ\s+बोलिए|हाँ\s+बोलो|हाँ\s+बिल्कुल|"
    r"हाँ\s+हो\s+सकती\s+है(?:[,\s]+(?:बताइए|बताओ|बोलिए))?|"
    r"हो\s+सकती\s+है(?:[,\s]+(?:बताइए|बताओ|बोलिए))?"
    r")(?:[\s,.।!]*)$",
    re.IGNORECASE,
)


_LATIN_QUESTION_HINT_RE = re.compile(
    r"\b(?:what|which|why|how|when|where|who|whom|whose|fees?|charges?|cost|price|explain|approved|approval|"
    r"kya|kaun|kaunsa|kaun\s+sa|konsa|kis|kisko|kiske|kahan|kab|kaisa|kaise|kaisi|"
    r"kitna|kitni|kitne|kyun|kyu)\b",
    re.IGNORECASE,
)
_DEVANAGARI_QUESTION_HINT_RE = re.compile(
    r"(?:क्या|कौन|कौनसा|कौन\s+सा|किस|किसको|किसके|कहाँ|कहां|कब|कैसा|कैसे|कैसी|"
    r"कितना|कितनी|कितने|क्यों|किसलिए|शुल्क|फीस)"
)


def _looks_like_question(text: str) -> bool:
    """Return True when caller text asks a question, even if STT omitted '?'."""
    cleaned = text.strip()
    if not cleaned:
        return False
    if "?" in cleaned:
        return True
    if _LATIN_QUESTION_HINT_RE.search(cleaned) is not None:
        return True
    return _DEVANAGARI_QUESTION_HINT_RE.search(cleaned) is not None


_EXPLICIT_ENGLISH_REQUEST_PATTERNS = (
    "in english",
    "speak english",
    "english please",
    "only english",
    "english mein",
    "english me",
    "अंग्रेजी",
    "इंग्लिश",
    "english में",
)


def _prefers_explicit_english(lowered: str) -> bool:
    return _contains_any(lowered, _EXPLICIT_ENGLISH_REQUEST_PATTERNS)


def _is_pure_permission_reply(text: str) -> bool:
    """Return True only when caller gives pure 2-minute permission without questions."""
    cleaned = text.strip()
    if not cleaned or _looks_like_question(cleaned):
        return False
    return _PURE_PERMISSION_REPLY_RE.match(cleaned) is not None


_QUALIFICATION_INFO_RE = re.compile(
    r"(?:"
    r"\b(?:diploma|degree|b\.?tech|branch|specialization|specialisation|"
    r"mechanical|electrical|civil|electronics|computer|cs|it|automobile|"
    r"job|working|work|experience|exp|fresher|freshers|unemployed|searching|"
    r"year|years|yr|yrs|month|months|goal|goals|career|planning|plan|"
    r"callback|call\s*back|time|timing|schedule|morning|afternoon|evening|night|"
    r"\d{1,2}\s*(?:pm|am|p\.m\.|a\.m\.)|fees?|cost|charges?|university|universities|college|approved|approval|"
    r"info|information|details?|doubt|question|busy|later|tomorrow|kal|aaj|"
    r"btech|completed?|complete|pursuing|passout|pass\s*out|kar\s+liya|kar\s+raha|karta|karti|"
    r"shaam|subah|dopahar|baje|saal|mahine|abhi\s+nahi|soch|shayad|maybe|unsure)\b|"
    r"डिप्लोमा|डिग्री|बीटेक|बी\.?टेक|ब्रांच|स्पेशलाइजेशन|"
    r"मैकेनिकल|इलेक्ट्रिकल|सिविल|इलेक्ट्रॉनिक्स|कंप्यूटर|"
    r"जॉब|नौकरी|काम|अनुभव|साल|महीने|फ्रेशर|"
    r"करियर|गोल|प्लान|कॉल\s*बैक|टाइम|समय|सुबह|शाम|दोपहर|बजे|"
    r"फीस|शुल्क|जानकारी|यूनिवर्सिटी|कॉलेज|व्यस्त|बाद\s+में|कल|शायद|सोच|पता\s+नहीं"
    r")",
    re.IGNORECASE,
)


def _contains_qualification_info(text: str) -> bool:
    """Return True when text contains qualification, Q&A, hesitation, or scheduling terms."""
    cleaned = text.strip()
    if not cleaned:
        return False
    return _QUALIFICATION_INFO_RE.search(cleaned) is not None


_STAGE3_SESSION_OBJECT_PATTERN = (
    r"(?:(?:ये|यह|इस|this|the|that|a)\s+)?"
    r"(?:(?:free|फ्री)\s+)?"
    r"(?:(?:one[- ]to[- ]one|1[- ]to[- ]1)\s+)?"
    r"(?:(?:mentorship|मेंटरशिप|career\s+guidance)\s+)?"
    r"(?:session|सेशन|mentorship|से\s+(?:sir|सर)|se\s+(?:sir|सर))"
)

_PURE_STAGE3_AGREEMENT_RE = re.compile(
    r"^(?:"
    r"(?:yes|yeah|yep|sure|okay|ok|definitely|absolutely|of\s+course)"
    r"(?:[,\s]+(?:please|sure|definitely|go\s+ahead))?|"
    r"(?:yes|yeah|yep|sure|okay|ok)[,\s]+(?:i\s+(?:am|'m)\s+interested|interested)"
    rf"(?:\s+(?:in|for)\s+{_STAGE3_SESSION_OBJECT_PATTERN})?|"
    r"(?:yes|yeah|yep|sure)[,\s]+(?:i\s+(?:want|would\s+like)\s+(?:to\s+(?:take|join|attend))?|"
    r"please\s+(?:proceed|go\s+ahead|schedule|book))"
    rf"(?:\s+{_STAGE3_SESSION_OBJECT_PATTERN})?|"
    rf"i\s+(?:am|'m)\s+interested(?:\s+(?:in|for)\s+{_STAGE3_SESSION_OBJECT_PATTERN})?|"
    rf"interested(?:\s+(?:hoon|hu|hun|हूँ|हूं))?(?:\s+(?:in|for)\s+{_STAGE3_SESSION_OBJECT_PATTERN})?|"
    r"(?:haan|han|haanji|hanji|haan\s+ji|han\s+ji|ji|ji\s+haan|ji\s+han)"
    r"(?:[,\s]+(?:ji[,\s]+)?(?:bilkul|zaroor|bataiye|batao|boliye|"
    r"interested(?:\s+(?:hoon|hu|hun))?|"
    rf"(?:main\s+|mujhe\s+)?(?:(?:{_STAGE3_SESSION_OBJECT_PATTERN})\s+)?(?:lena|karna|judna|join\s+karna|attend\s+karna)\s+"
    rf"(?:chahunga|chahungi|chahta\s+hu[n]?|chahti\s+hu[n]?|hai)(?:\s+{_STAGE3_SESSION_OBJECT_PATTERN})?))?|"
    rf"(?:bilkul|zaroor|thik\s+hai|theek\s+hai)(?:[,\s]+(?:(?:main\s+|mujhe\s+)?(?:(?:{_STAGE3_SESSION_OBJECT_PATTERN})\s+)?(?:lena|karna|judna)\s+(?:chahunga|chahungi|hai)(?:\s+{_STAGE3_SESSION_OBJECT_PATTERN})?))?|"
    r"(?:हाँ|हां|हाँ\s+जी|हां\s+जी|जी|जी\s+हाँ|जी\s+हां)"
    r"(?:[,\s]+(?:जी[,\s]+)?(?:बिल्कुल|ज़रूर|जरूर|बताइए|बताओ|बोलिए|"
    rf"(?:मैं\s+|मुझे\s+)?(?:(?:{_STAGE3_SESSION_OBJECT_PATTERN})\s+)?interested\s+(?:हूँ|हूं)|"
    rf"(?:मैं\s+|मुझे\s+)?(?:(?:{_STAGE3_SESSION_OBJECT_PATTERN})\s+)?(?:इंटरेस्टेड\s+(?:हूँ|हूं))|"
    rf"(?:मैं\s+|मुझे\s+)?(?:(?:{_STAGE3_SESSION_OBJECT_PATTERN})\s+)?(?:लेना|करना|जुड़ना|जॉइन\s+करना|अटेंड\s+करना)\s+"
    rf"(?:चाहूँगा|चाहूंगा|चाहूँगी|चाहूंगी|चाहता\s+हूँ|चाहती\s+हूँ|है)"
    rf"(?:\s+{_STAGE3_SESSION_OBJECT_PATTERN})?))?|"
    rf"(?:मैं\s+|मुझे\s+)?(?:(?:{_STAGE3_SESSION_OBJECT_PATTERN})\s+)?(?:लेना|करना|जुड़ना)\s+"
    rf"(?:चाहूँगा|चाहूंगा|चाहूँगी|चाहूंगी)(?:\s+{_STAGE3_SESSION_OBJECT_PATTERN})?|"
    rf"(?:बिल्कुल|ज़रूर|जरूर|ठीक\s+है|बिल्कुल\s+ठीक\s+है)(?:[,\s]+(?:मैं\s+|मुझे\s+)?(?:(?:{_STAGE3_SESSION_OBJECT_PATTERN})\s+)?(?:लेना|करना|जुड़ना)\s+(?:चाहूँगा|चाहूंगा|चाहूँगी|चाहूंगी|है)(?:\s+{_STAGE3_SESSION_OBJECT_PATTERN})?)?"
    r")(?:[\s,.।॥!?]*(?:sir|सर|जी|please)?)?(?:[\s,.।॥!?]*)$",
    re.IGNORECASE,
)


def _is_pure_stage3_agreement(text: str) -> bool:
    """Return True strictly for pure Stage 2 mentorship agreement with no questions/details."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if (
        not cleaned
        or _looks_like_question(cleaned)
        or _DECLINE_PIVOT_RE.search(cleaned) is not None
        or _contains_qualification_info(cleaned)
    ):
        return False
    return _PURE_STAGE3_AGREEMENT_RE.match(cleaned) is not None


class GenericRoleAdapter:
    """Profile-driven `TurnRoleAdapter` with Python identity gate and `close_on` rules."""

    def __init__(
        self,
        *,
        context_data: Mapping[str, Any] | None = None,
        context_fields: Sequence[str] = (),
        close_on: Sequence[str] = (),
        opening_greeting: str | None = None,
        fallback_opening_greeting: str | None = None,
        agent_name: str = "Sara",
        mode_label: str | None = None,
        base_runtime_context: str | None = None,
        require_identity_verification: bool = True,
        secrets_to_redact: tuple[str, ...] = (),
        wrong_person_reply: str = _DEFAULT_WRONG_PERSON_REPLY,
        initial_stage: str = "identity_check",
        stage_1b_fast_reply: str | None = None,
        stage_2_fast_reply: str | None = None,
        stage_3_fast_reply: str | None = None,
    ) -> None:
        self._context_data: dict[str, Any] = dict(context_data) if context_data else {}
        self._context_fields: tuple[str, ...] = tuple(context_fields)
        self._close_on: frozenset[str] = frozenset(
            v.strip().lower() for v in close_on if isinstance(v, str) and v.strip()
        )
        self._opening_greeting_template = opening_greeting
        self._fallback_opening_greeting = fallback_opening_greeting
        self._agent_name = agent_name.strip() or "Sara"
        self._mode_label = mode_label.strip() if isinstance(mode_label, str) and mode_label.strip() else None
        self._base_runtime_context = (base_runtime_context or "").strip()
        self._require_identity_verification = bool(require_identity_verification)
        self._wrong_person_reply = wrong_person_reply

        self._target_names: tuple[str, ...] = (
            _extract_target_names(self._context_data, self._context_fields)
            if self._require_identity_verification
            else ()
        )
        protected_values: tuple[str, ...] = (
            _collect_protected_context_values(self._context_data, self._context_fields)
            if self._require_identity_verification
            else ()
        )
        never_disclose_values = _collect_never_disclose_context_values(self._context_data)

        self._security_state = SecurityState()
        self._policy = SecurityPolicy(
            require_identity_verification=self._require_identity_verification,
            target_names=self._target_names,
            protected_values=protected_values,
            never_disclose_values=never_disclose_values,
            secrets_to_redact=tuple(secrets_to_redact),
        )
        self._input_gate = InputSecurityGate(self._policy)
        self._output_gate = OutputSecurityGate(self._policy)
        self._on_history_reset: Callable[[], None] | None = None
        self._stage: str = initial_stage
        self._stage_1b_fast_reply: str | None = (
            stage_1b_fast_reply.strip()
            if isinstance(stage_1b_fast_reply, str) and stage_1b_fast_reply.strip()
            else None
        )
        self._stage_2_fast_reply: str | None = (
            stage_2_fast_reply.strip()
            if isinstance(stage_2_fast_reply, str) and stage_2_fast_reply.strip()
            else None
        )
        self._stage_3_fast_reply: str | None = (
            stage_3_fast_reply.strip()
            if isinstance(stage_3_fast_reply, str) and stage_3_fast_reply.strip()
            else None
        )
        self._stage_1b_sent: bool = False
        self._stage_2_sent: bool = False
        raw_last_stage = str(self._context_data.get("last_completed_stage") or "").strip().lower()
        self._stage_3_sent: bool = any(
            marker in raw_last_stage
            for marker in ("stage_3", "stage_4", "stage_5", "diploma", "experience", "callback")
        )
        self._post_stage2_llm_turn_seen: bool = False
        self._qualification_info_seen: bool = False
        self._non_question_turns_after_greeting: int = 0
        self._pending_close: bool = False
        self._call_closed: bool = False
        self._wrong_person_detected: bool = False
        self._last_reply_privacy_blocked: bool = False
        self._active_language: str | None = None

    @property
    def security_policy(self) -> SecurityPolicy:
        """Return the adapter's trusted Python `SecurityPolicy`."""
        return self._policy

    @property
    def security_state(self) -> SecurityState:
        """Return the adapter's mutable `SecurityState`."""
        return self._security_state

    @property
    def identity_verified(self) -> bool:
        """Return True only when identity was confirmed against a known student name."""
        return (
            self._security_state.identity_verified
            and not self.wrong_person_detected
            and bool(self._target_names)
        )

    @property
    def is_call_closed(self) -> bool:
        """Return True once terminal farewell playback completed uninterrupted."""
        return self._call_closed or self._security_state.call_closed

    @property
    def wrong_person_detected(self) -> bool:
        return self._wrong_person_detected or self._security_state.wrong_person_detected

    @property
    def active_language(self) -> str | None:
        return self._active_language

    @property
    def stage_label(self) -> str | None:
        return self._stage

    @property
    def last_reply_privacy_blocked(self) -> bool:
        return self._last_reply_privacy_blocked

    def _allowed_greeting_values(self) -> dict[str, Any]:
        """Expose only identity-safe placeholders before verification succeeds."""
        if not self._require_identity_verification or self.identity_verified:
            return {
                field: self._context_data[field]
                for field in self._context_fields
                if field in self._context_data
            }
        return {
            field: self._context_data[field]
            for field in self._context_fields
            if field in _NAME_CONTEXT_KEYS and field in self._context_data
        }

    def get_opening_greeting(self) -> str | None:
        """Render optional opening greeting without exposing gated fields pre-verification."""
        if not isinstance(self._opening_greeting_template, str) or not self._opening_greeting_template.strip():
            return None
        return format_opening_greeting(
            self._opening_greeting_template,
            self._allowed_greeting_values(),
            fallback_greeting=self._fallback_opening_greeting,
            agent_name=self._agent_name,
        )

    def confirm_opening_played(self, *, interrupted: bool) -> None:
        return None

    def bind_history_reset(self, callback: Callable[[], None]) -> None:
        self._on_history_reset = callback

    def _build_runtime_context(self) -> str:
        """Construct runtime context respecting `context_fields` and identity verification."""
        if not self._require_identity_verification:
            if self._base_runtime_context:
                return self._base_runtime_context
            lines: list[str] = ["Mode: GENERAL"]
            if self._mode_label:
                lines.append(f"Agent Mode: {self._mode_label}")
            for field_name in self._context_fields:
                raw = self._context_data.get(field_name)
                if raw is not None and str(raw).strip():
                    lines.append(f"{format_context_field_label(field_name)}: {str(raw).strip()}")
            return "\n".join(lines)

        lines = ["Mode: GENERAL"]
        if self._mode_label:
            lines.append(f"Agent Mode: {self._mode_label}")
        if self._active_language is not None:
            lines.append(f"Active Language: {self._active_language}")

        verified = self.identity_verified
        if self.wrong_person_detected:
            lines.append("Identity Status: WRONG_PERSON_LOCKDOWN")
        elif verified:
            lines.append("Identity Status: VERIFIED")
        else:
            lines.append(
                "Identity Status: UNVERIFIED (Confirm the person's name before discussing any private details.)"
            )

        for field_name in self._context_fields:
            is_name_field = field_name in _NAME_CONTEXT_KEYS
            if not is_name_field and not verified:
                continue
            raw = self._context_data.get(field_name)
            if isinstance(raw, bool) or raw is None:
                continue
            cleaned = str(raw).strip()
            if cleaned:
                lines.append(f"{format_context_field_label(field_name)}: {cleaned}")

        return "\n".join(lines)

    def _allow_standalone_no(self) -> bool:
        """Keep bare 'no'/'nahi' open in GenericRoleAdapter; subclasses may override."""
        return False

    def _update_stage_for_intent(self, intent: str) -> None:
        """Update conversation stage cleanly based on deterministic intent classification."""
        if intent == "identity_confirmed" or self.identity_verified:
            if self._stage == "identity_check":
                self._stage = "active"
        if intent == "counsellor_requested":
            self._stage = "counsellor_callback"
        elif intent == "interested":
            self._stage = "interested_callback"
        elif intent == "unsure":
            self._stage = "unsure"

    def prepare_turn(
        self,
        user_text: str,
        *,
        detected_language: str | None = None,
        language_confidence: float | None = None,
    ) -> PreparedTurn:
        """Enforce identity gate, `close_on` intent rules, and build sanitized `PreparedTurn`."""
        cleaned = user_text.strip()
        if cleaned:
            self._active_language = resolve_turn_language(
                cleaned,
                current_language=self._active_language or "hi-IN",
                detected_language=detected_language,
                language_confidence=language_confidence,
                student_name=" ".join(self._target_names) if self._target_names else None,
            )
        if self.is_call_closed:
            return PreparedTurn(
                user_text=cleaned,
                runtime_context=self._build_runtime_context(),
                forced_reply=(
                    self._wrong_person_reply
                    if self.wrong_person_detected and self._require_identity_verification
                    else None
                ),
                call_closed=True,
                wrong_person_detected=self.wrong_person_detected,
                stage_label=self._stage,
                active_language=self._active_language,
                skip_history_commit=self.wrong_person_detected or self.is_call_closed,
            )

        intent = classify_user_close_intent(
            cleaned,
            stage=self._stage,
            allow_standalone_no=self._allow_standalone_no(),
        )
        lowered = cleaned.lower()
        target_name_tokens = {
            part.lower()
            for name in self._target_names
            for part in re.findall(r"[a-zA-Z\u0900-\u097F0-9]+", name)
            if len(part) >= 2
        }
        has_explicit_identity_hint = (
            _contains_any(lowered, _EXPLICIT_WRONG_PERSON_IDENTITY_HINTS)
            or has_third_party_relation_claim(cleaned)
            or any(
                (re.search(rf"\b{re.escape(tok)}\b", lowered) is not None)
                if tok.isascii()
                else (tok in lowered)
                for tok in target_name_tokens
            )
        )
        bypass_identity_match_for_non_identity_intent = (
            intent in ("unsure", "counsellor_requested", "not_interested")
            and not has_explicit_identity_hint
        )

        if (
            bypass_identity_match_for_non_identity_intent
            and not self._security_state.locked_down
            and not self._security_state.wrong_person_detected
        ):
            was_verified_before = self.identity_verified
            gate_res = InputGateResult(
                action=InputGateAction.ALLOW,
                identity_verified=self._security_state.identity_verified,
                wrong_person_detected=False,
                locked_down=False,
                reset_history_required=False,
            )
        else:
            was_verified_before = self.identity_verified
            awaiting_identity = (
                self._require_identity_verification
                and not self._security_state.identity_verified
                and not self._security_state.wrong_person_detected
            )
            gate_res = self._input_gate.evaluate(
                cleaned,
                self._security_state,
                awaiting_identity=awaiting_identity,
                on_history_reset=self._on_history_reset,
            )
            if (
                self._require_identity_verification
                and self._security_state.identity_verified
                and gate_res.action != InputGateAction.WRONG_PERSON
                and _contains_any(lowered, _POST_VERIFICATION_WRONG_PERSON_HINTS)
                and self._input_gate.classify_identity(cleaned) == "wrong_person"
            ):
                self._security_state.lock_down_wrong_person()
                if self._on_history_reset is not None:
                    self._on_history_reset()
                gate_res = InputGateResult(
                    action=InputGateAction.WRONG_PERSON,
                    identity_verified=False,
                    wrong_person_detected=True,
                    locked_down=True,
                    reset_history_required=True,
                    reason="post_verification_wrong_person",
                )

        # Fail closed: if no student target name exists, identity can never be confirmed.
        if self._require_identity_verification and not self._target_names:
            self._security_state.identity_verified = False

        if gate_res.wrong_person_detected or gate_res.action == InputGateAction.WRONG_PERSON:
            self._wrong_person_detected = True
            self._security_state.lock_down_wrong_person()
            self._stage = "wrong_person_closure"
            self._pending_close = "wrong_person" in self._close_on
            return PreparedTurn(
                user_text=cleaned,
                runtime_context=self._build_runtime_context(),
                forced_reply=self._wrong_person_reply if self._require_identity_verification else None,
                call_closed=self.is_call_closed,
                wrong_person_detected=True,
                stage_label=self._stage,
                active_language=self._active_language,
                input_gate_result=gate_res,
                skip_history_commit=True,
            )

        self._pending_close = False
        self._update_stage_for_intent(intent)

        if _contains_qualification_info(cleaned):
            self._qualification_info_seen = True

        if (
            self._stage_1b_fast_reply is not None
            and not self._stage_1b_sent
            and not was_verified_before
            and self.identity_verified
            and not _prefers_explicit_english(lowered)
            and not _looks_like_question(cleaned)
            and intent not in ("not_interested", "counsellor_requested", "unsure")
            and not _contains_any(
                lowered,
                (
                    "busy",
                    "later",
                    "call back",
                    "callback",
                    "diploma",
                    "btech",
                    "b.tech",
                    "working",
                    "experience",
                    "व्यस्त",
                    "बाद में",
                    "कॉल बैक",
                    "डिप्लोमा",
                    "अनुभव",
                ),
            )
        ):
            self._stage_1b_sent = True
            self._stage = "active"
            return PreparedTurn(
                user_text=cleaned,
                runtime_context=self._build_runtime_context(),
                forced_reply=self._stage_1b_fast_reply,
                call_closed=self.is_call_closed,
                wrong_person_detected=False,
                stage_label=self._stage,
                active_language=self._active_language,
                input_gate_result=gate_res,
                skip_history_commit=False,
            )

        if (
            self._stage_2_fast_reply is not None
            and not self._stage_2_sent
            and not _prefers_explicit_english(lowered)
            and (self._stage_1b_sent or self._non_question_turns_after_greeting >= 1)
            and intent not in ("not_interested", "counsellor_requested", "unsure")
            and _is_pure_permission_reply(cleaned)
        ):
            self._stage_2_sent = True
            self._stage = "active"
            return PreparedTurn(
                user_text=cleaned,
                runtime_context=self._build_runtime_context(),
                forced_reply=self._stage_2_fast_reply,
                call_closed=self.is_call_closed,
                wrong_person_detected=False,
                stage_label=self._stage,
                active_language=self._active_language,
                input_gate_result=gate_res,
                skip_history_commit=False,
            )

        if (
            self._stage_3_fast_reply is not None
            and not self._stage_3_sent
            and self._stage_2_sent
            and not self._post_stage2_llm_turn_seen
            and not self._qualification_info_seen
            and self.identity_verified
            and not _prefers_explicit_english(lowered)
            and intent in ("interested", "continue")
            and _is_pure_stage3_agreement(cleaned)
        ):
            self._stage_3_sent = True
            self._stage = "active"
            return PreparedTurn(
                user_text=cleaned,
                runtime_context=self._build_runtime_context(),
                forced_reply=self._stage_3_fast_reply,
                call_closed=self.is_call_closed,
                wrong_person_detected=False,
                stage_label=self._stage,
                active_language=self._active_language,
                input_gate_result=gate_res,
                skip_history_commit=False,
            )

        if self._stage_2_sent:
            self._post_stage2_llm_turn_seen = True

        if not _looks_like_question(cleaned) and intent not in (
            "not_interested",
            "counsellor_requested",
            "unsure",
        ):
            self._non_question_turns_after_greeting += 1

        if intent == "not_interested" and "not_interested" in self._close_on:
            self._stage = "call_closure"
            self._pending_close = True

        runtime_ctx = self._build_runtime_context()
        if self._pending_close and intent == "not_interested":
            runtime_ctx = (
                f"{runtime_ctx}\n"
                "Detected Student Intent: not_interested\n"
                "- Deliver a polite closing farewell now without asking for a follow-up."
            )

        skip_commit = bool(
            self._require_identity_verification
            and (self.wrong_person_detected or self.is_call_closed)
        )
        return PreparedTurn(
            user_text=cleaned,
            runtime_context=runtime_ctx,
            call_closed=self.is_call_closed,
            wrong_person_detected=self.wrong_person_detected,
            stage_label=self._stage,
            active_language=self._active_language,
            input_gate_result=gate_res,
            skip_history_commit=skip_commit,
        )

    def evaluate_output(
        self,
        raw_reply: str,
        *,
        secrets: tuple[str, ...] = (),
    ) -> OutputGateResult:
        """Evaluate LLM output through `OutputSecurityGate` and placeholder guard."""
        del secrets
        result = guard_template_placeholders(
            self._output_gate.evaluate(raw_reply, self._security_state)
        )
        self._last_reply_privacy_blocked = bool(result.blocked)
        return result

    def finalize_turn(self, *, interrupted: bool = False) -> None:
        """Mark call closed only after uninterrupted closure playback."""
        if self._last_reply_privacy_blocked:
            self._last_reply_privacy_blocked = False
            self._pending_close = False
            return
        if interrupted:
            self._pending_close = False
            return
        if self._pending_close:
            self._call_closed = True
            self._security_state.mark_closed()
            self._pending_close = False

    def snapshot_state(self) -> dict[str, Any]:
        """Capture mutable adapter and security flags before a turn for rollback."""
        return {
            "security": (
                self._security_state.identity_verified,
                self._security_state.wrong_person_detected,
                self._security_state.locked_down,
                self._security_state.call_closed,
            ),
            "stage": self._stage,
            "stage_1b_sent": self._stage_1b_sent,
            "stage_2_sent": self._stage_2_sent,
            "stage_3_sent": self._stage_3_sent,
            "post_stage2_llm_turn_seen": self._post_stage2_llm_turn_seen,
            "qualification_info_seen": self._qualification_info_seen,
            "non_question_turns_after_greeting": self._non_question_turns_after_greeting,
            "pending_close": self._pending_close,
            "call_closed": self._call_closed,
            "wrong_person_detected": self._wrong_person_detected,
            "last_reply_privacy_blocked": self._last_reply_privacy_blocked,
            "active_language": self._active_language,
        }

    def restore_state(self, snapshot: dict[str, Any]) -> None:
        """Restore mutable adapter and security state when a pre-audio LLM turn is superseded."""
        id_ver, wrong, locked, closed = snapshot["security"]
        self._security_state.identity_verified = id_ver
        self._security_state.wrong_person_detected = wrong
        self._security_state.locked_down = locked
        self._security_state.call_closed = closed
        self._stage = snapshot["stage"]
        self._stage_1b_sent = snapshot["stage_1b_sent"]
        self._stage_2_sent = snapshot["stage_2_sent"]
        self._stage_3_sent = snapshot["stage_3_sent"]
        self._post_stage2_llm_turn_seen = snapshot["post_stage2_llm_turn_seen"]
        self._qualification_info_seen = snapshot["qualification_info_seen"]
        self._non_question_turns_after_greeting = snapshot["non_question_turns_after_greeting"]
        self._pending_close = snapshot["pending_close"]
        self._call_closed = snapshot["call_closed"]
        self._wrong_person_detected = snapshot["wrong_person_detected"]
        self._last_reply_privacy_blocked = snapshot["last_reply_privacy_blocked"]
        self._active_language = snapshot["active_language"]
