"""Python-owned workflow stage transitions, classification, and validation helpers."""

from __future__ import annotations

import json
import re
from typing import Any

from security.input_gate import (
    _THIRD_PARTY_RELATION_TOKENS,
    _TOKEN_RE,
    _WRONG_PERSON_PHRASES,
    classify_identity_against_names,
)
from security.normalization import (
    METADATA_TAG_RE,
    strip_and_parse_workflow_metadata,
)
from workflows.models import (
    FeedbackSentiment,
    FeedbackSummary,
    PostAdmissionStage,
    StudentContext,
    WorkflowSessionState,
)

_TOKEN_RE = re.compile(r"[a-zA-Z\u0900-\u0963\u0966-\u097F0-9']+")
_RATING_RE = re.compile(r"\b(\d{1,2})\s*(?:/|out of)\s*(5|10)\b|\b([1-5])\s*stars?\b", re.I)

_BARE_AMBIGUOUS_TOKENS = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "no",
        "hello",
        "hi",
        "hey",
        "haan",
        "han",
        "hanji",
        "haanji",
        "ji",
        "ok",
        "okay",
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
    # Explicit negation phrases (English & Hinglish)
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

# Negation tokens that immediately invalidate an affirmative context (English + Hinglish + Hindi).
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

# Strong, unambiguous, self-identifying affirmation tokens.
# Deliberately excludes bare "i", "am", "is", "this", "main" which appear in denial sentences.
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
        "papa",
        "mummy",
        "भाई",
        "बहन",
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

_POSITIVE_FEEDBACK_WORDS = frozenset(
    {
        "good",
        "great",
        "nice",
        "helpful",
        "polite",
        "friendly",
        "amazing",
        "awesome",
        "excellent",
        "smooth",
        "best",
        "happy",
        "satisfied",
        "cooperative",
        "supportive",
        "well",
        "accha",
        "acchi",
        "achha",
        "achhi",
        "acha",
        "badhiya",
        "badiya",
        "sahi",
        "mast",
        "khush",
        "अच्छा",
        "बढ़िया",
        "सही",
    }
)

_NEUTRAL_FEEDBACK_WORDS = frozenset(
    {
        "okay",
        "ok",
        "fine",
        "average",
        "alright",
        "normal",
        "theek",
        "thik",
        "chalega",
        "ठीक",
    }
)

_NEGATIVE_FEEDBACK_WORDS = frozenset(
    {
        "bad",
        "poor",
        "rude",
        "worst",
        "slow",
        "unhappy",
        "disappointed",
        "terrible",
        "horrible",
        "problem",
        "issue",
        "complaint",
        "delay",
        "delayed",
        "ignored",
        "bekar",
        "bura",
        "kharab",
        "kharaab",
        "galat",
        "pareshan",
        "gussa",
        "बुरा",
        "खराब",
        "गलत",
        "समस्या",
    }
)

_NEGATIVE_FEEDBACK_PHRASES = (
    "not good",
    "not satisfied",
    "not happy",
    "not helpful",
    "did not help",
    "didn't help",
    "no response",
    "not responding",
    "achha nahi",
    "accha nahi",
    "theek nahi",
    "help nahi",
    "अच्छा नहीं",
    "ठीक नहीं",
    "संतुष्ट नहीं",
)

_UNAMBIGUOUS_CLOSING_PHRASES = (
    "no thanks",
    "no thank you",
    "nothing else",
    "nothing more",
    "that's all",
    "that is all",
    "all clear",
    "all good",
    "all set",
    "i am good",
    "bye",
    "goodbye",
    "kuch nahi",
    "bas itna hi",
    "कुछ नहीं",
    "बस इतना ही",
    "aur kuch nahi",
    "और कुछ नहीं",
    "no questions",
    "no other questions",
    "no more questions",
    "no any questions",
    "koi question nahi",
    "koi doubt nahi",
    "कोई question नहीं",
    "कोई doubt नहीं",
)

_SHORT_CLOSING_CORE_TOKENS = frozenset(
    {
        "no",
        "nahi",
        "nahin",
        "नहीं",
        "dhanyavaad",
        "धन्यवाद",
        "bye",
        "goodbye",
    }
)

_SHORT_CLOSING_ALLOWED_TOKENS = _SHORT_CLOSING_CORE_TOKENS | frozenset(
    {
        "ji",
        "जी",
        "haan",
        "han",
        "हाँ",
        "हां",
        "ok",
        "okay",
        "ठीक",
        "theek",
        "thik",
        "hai",
        "हैं",
        "है",
        "thank",
        "thanks",
        "you",
        "for",
        "now",
        "question",
        "questions",
        "doubt",
        "doubts",
        "koi",
        "कोई",
        "nothing",
        "else",
        "more",
        "other",
        "any",
        "aur",
        "और",
        "kuch",
        "कुछ",
        "bas",
        "बस",
        "itna",
        "इतना",
        "hi",
        "ही",
        "sir",
        "mam",
        "ma'am",
        "sara",
        "सारा",
    }
)

_EXPLICIT_CALL_ENDING_PHRASES = (
    "no thanks",
    "no thank you",
    "nothing else",
    "nothing more",
    "that's all",
    "that is all",
    "bye",
    "goodbye",
    "kuch nahi chahiye",
    "aur kuch nahi",
    "bas itna hi",
    "नहीं, thank you",
    "नहीं thank you",
    "नहीं धन्यवाद",
    "कुछ नहीं चाहिए",
    "और कुछ नहीं",
    "बस इतना ही",
)

_ACK_CONFIRMATION_WORDS = frozenset(
    {
        "yes",
        "yeah",
        "ok",
        "okay",
        "sure",
        "fine",
        "alright",
        "understood",
        "got",
        "noted",
        "will",
        "submit",
        "submitted",
        "upload",
        "uploaded",
        "send",
        "tomorrow",
        "later",
        "done",
        "already",
        "haan",
        "han",
        "ji",
        "theek",
        "no",
        "nahi",
        "nahin",
        "नहीं",
        "हाँ",
        "हां",
        "जी",
        "thik",
        "kar",
        "dunga",
        "dungi",
        "bhej",
        "हाँ",
        "जी",
        "ठीक",
    }
)


class InvalidWorkflowTransitionError(ValueError):
    """Raised when code attempts an invalid post-admission stage transition."""


ALLOWED_WORKFLOW_TRANSITIONS: dict[PostAdmissionStage, frozenset[PostAdmissionStage]] = {
    PostAdmissionStage.CALL_OPENING: frozenset(
        {
            PostAdmissionStage.AVAILABILITY_CONFIRMATION,
            PostAdmissionStage.IDENTITY_VERIFICATION,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
            PostAdmissionStage.CALL_CLOSURE,
        }
    ),
    PostAdmissionStage.AVAILABILITY_CONFIRMATION: frozenset(
        {
            PostAdmissionStage.AVAILABILITY_CONFIRMATION,
            PostAdmissionStage.IDENTITY_VERIFICATION,
            PostAdmissionStage.RECORDING_DISCLOSURE,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.RECORDING_DISCLOSURE: frozenset(
        {
            PostAdmissionStage.RECORDING_DISCLOSURE,
            PostAdmissionStage.COUNSELOR_FEEDBACK,
            PostAdmissionStage.IDENTITY_VERIFICATION,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.IDENTITY_VERIFICATION: frozenset(
        {
            PostAdmissionStage.IDENTITY_VERIFICATION,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
            PostAdmissionStage.CONGRATULATIONS,
            PostAdmissionStage.CONTACT_VERIFICATION,
        }
    ),
    PostAdmissionStage.BUSY_CALLBACK: frozenset(
        {
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.CALL_CLOSURE,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.WRONG_PERSON: frozenset(
        {
            PostAdmissionStage.WRONG_PERSON,
            PostAdmissionStage.CALL_CLOSURE,
        }
    ),
    PostAdmissionStage.CONGRATULATIONS: frozenset(
        {
            PostAdmissionStage.CONGRATULATIONS,
            PostAdmissionStage.RECORDING_DISCLOSURE,
            PostAdmissionStage.COUNSELOR_FEEDBACK,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.CONTACT_VERIFICATION: frozenset(
        {
            PostAdmissionStage.CONTACT_VERIFICATION,
            PostAdmissionStage.COUNSELOR_FEEDBACK,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.COUNSELOR_FEEDBACK: frozenset(
        {
            PostAdmissionStage.COUNSELOR_FEEDBACK,
            PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.EXPERIENCE_FEEDBACK: frozenset(
        {
            PostAdmissionStage.EXPERIENCE_FEEDBACK,
            PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT: frozenset(
        {
            PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT,
            PostAdmissionStage.DOCUMENT_FOLLOWUP,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.DOCUMENT_FOLLOWUP: frozenset(
        {
            PostAdmissionStage.DOCUMENT_FOLLOWUP,
            PostAdmissionStage.REFERRAL_PROGRAM,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.CV_KIT_EXPLANATION: frozenset(
        {
            PostAdmissionStage.CV_KIT_EXPLANATION,
            PostAdmissionStage.SUBSIDY_INFO,
            PostAdmissionStage.FEEDBACK_LINK,
            PostAdmissionStage.QUESTIONS_AND_CONCERNS,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.SUBSIDY_INFO: frozenset(
        {
            PostAdmissionStage.SUBSIDY_INFO,
            PostAdmissionStage.FEEDBACK_LINK,
            PostAdmissionStage.QUESTIONS_AND_CONCERNS,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.FEEDBACK_LINK: frozenset(
        {
            PostAdmissionStage.FEEDBACK_LINK,
            PostAdmissionStage.REFERRAL_PROGRAM,
            PostAdmissionStage.CREATOR_CLUB,
            PostAdmissionStage.QUESTIONS_AND_CONCERNS,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.REFERRAL_PROGRAM: frozenset(
        {
            PostAdmissionStage.REFERRAL_PROGRAM,
            PostAdmissionStage.QUESTIONS_AND_CONCERNS,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.CREATOR_CLUB: frozenset(
        {
            PostAdmissionStage.CREATOR_CLUB,
            PostAdmissionStage.QUESTIONS_AND_CONCERNS,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.QUESTIONS_AND_CONCERNS: frozenset(
        {
            PostAdmissionStage.QUESTIONS_AND_CONCERNS,
            PostAdmissionStage.CALL_CLOSURE,
            PostAdmissionStage.BUSY_CALLBACK,
            PostAdmissionStage.WRONG_PERSON,
        }
    ),
    PostAdmissionStage.CALL_CLOSURE: frozenset(
        {
            PostAdmissionStage.CALL_CLOSURE,
        }
    ),
}


def transition_stage(
    state: WorkflowSessionState, target: PostAdmissionStage
) -> PostAdmissionStage:
    """Validate and apply a Python-owned stage transition."""
    current = state.stage
    if target not in ALLOWED_WORKFLOW_TRANSITIONS[current]:
        raise InvalidWorkflowTransitionError(
            f"Invalid post-admission workflow transition: {current.value} -> {target.value}"
        )
    if target != current and current not in state.completed_stages:
        if not (current == PostAdmissionStage.WRONG_PERSON and state.identity_verified):
            state.completed_stages.append(current)
    state.stage = target
    return state.stage


def classify_identity_response(
    user_text: str, student: StudentContext
) -> str:
    """Conservatively classify an identity verification turn via `security.input_gate`."""
    target_names = tuple(
        n for n in (student.full_name, student.full_name_devanagari) if n
    )
    return classify_identity_against_names(
        user_text,
        target_names,
        is_busy_fn=is_busy_student_response,
    )


def detect_early_topic(user_text: str) -> str | None:
    """Detect whether a user utterance asks early about another workflow topic."""
    lowered = user_text.lower()
    if any(k in lowered for k in ("cv kit", "welcome kit", "kit")):
        return "cv_kit"
    if any(k in lowered for k in ("subsidy", "scholarship", "cashback")):
        return "subsidy"
    if any(
        k in lowered
        for k in ("document", "documents", "aadhaar", "aadhar", "marksheet", "photo", "signature")
    ):
        return "documents"
    if any(k in lowered for k in ("mentor", "academic support", "non-academic")):
        return "mentor"
    if any(k in lowered for k in ("fee", "fees", "refund", "payment")):
        return "fees"
    return None


def extract_feedback_from_text(user_text: str) -> FeedbackSummary | None:
    """Extract optional rating, sentiment, and notes when feedback is genuinely provided."""
    cleaned = user_text.strip()
    if not cleaned:
        return None
    lowered = cleaned.lower()
    tokens = set(tok.lower() for tok in _TOKEN_RE.findall(cleaned))

    rating: int | None = None
    rating_match = _RATING_RE.search(cleaned)
    if rating_match:
        raw_num = rating_match.group(1) or rating_match.group(3)
        if raw_num is not None:
            rating = int(raw_num)

    has_negative = any(p in lowered for p in _NEGATIVE_FEEDBACK_PHRASES) or bool(
        tokens & _NEGATIVE_FEEDBACK_WORDS
    )
    positive_text = lowered
    for phrase in _NEGATIVE_FEEDBACK_PHRASES:
        if phrase in positive_text:
            positive_text = positive_text.replace(phrase, " ")
    positive_tokens = set(tok.lower() for tok in _TOKEN_RE.findall(positive_text))
    has_positive = bool(positive_tokens & _POSITIVE_FEEDBACK_WORDS)
    has_neutral = bool(tokens & _NEUTRAL_FEEDBACK_WORDS)

    # Do not confuse an unrelated question ("What about CV Kit?") with feedback.
    early_topic = detect_early_topic(cleaned)
    if early_topic is not None and not (has_negative or has_positive or rating is not None):
        return None

    # Ignore pure filler/clarification requests without evaluative feedback words.
    if not (has_negative or has_positive or has_neutral or rating is not None):
        return None

    if has_negative and has_positive:
        sentiment = FeedbackSentiment.MIXED
    elif has_negative:
        sentiment = FeedbackSentiment.NEGATIVE
    elif has_positive:
        sentiment = FeedbackSentiment.POSITIVE
    elif has_neutral:
        sentiment = FeedbackSentiment.NEUTRAL
    elif rating is not None:
        sentiment = (
            FeedbackSentiment.POSITIVE
            if rating >= 4
            else (FeedbackSentiment.NEGATIVE if rating <= 2 else FeedbackSentiment.NEUTRAL)
        )
    else:
        sentiment = FeedbackSentiment.UNKNOWN

    unresolved = (
        cleaned
        if sentiment in (FeedbackSentiment.NEGATIVE, FeedbackSentiment.MIXED)
        else None
    )
    return FeedbackSummary(
        collected=True,
        rating=rating,
        sentiment=sentiment,
        notes=cleaned,
        unresolved_complaint=unresolved,
    )


def classify_document_upload_response(user_text: str) -> str | None:
    """Classify a student's answer to whether they uploaded documents ('uploaded' | 'not_uploaded' | None)."""
    cleaned = user_text.strip()
    if not cleaned or "?" in cleaned:
        return None
    lowered = cleaned.lower()
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(cleaned)]
    if not tokens:
        return None
    token_set = set(tokens)

    not_uploaded_phrases = (
        "not yet",
        "not uploaded",
        "haven't uploaded",
        "havent uploaded",
        "have not uploaded",
        "didn't upload",
        "didnt upload",
        "did not upload",
        "abhi nahi",
        "abhi tak nahi",
        "nahi kiya",
        "nahi kiye",
        "nahi ki",
        "baki hai",
        "baaki hai",
        "pending",
        "will upload",
        "upload kar dunga",
        "upload kar doonga",
        "upload kar dungi",
        "upload karunga",
        "upload karungi",
        "upload tomorrow",
        "नहीं किया",
        "नहीं किए",
        "नहीं की",
        "अभी नहीं",
        "बाकी है",
        "upload कर दूँगा",
        "upload कर दूंगा",
        "upload कर दूँगी",
    )
    if any(phrase in lowered for phrase in not_uploaded_phrases):
        return "not_uploaded"

    if token_set & _NEGATION_TOKENS:
        return "not_uploaded"

    uploaded_phrases = (
        "already uploaded",
        "have uploaded",
        "uploaded",
        "submitted",
        "kar diya",
        "kar diye",
        "kar di",
        "कर दिया",
        "कर दिए",
        "कर दी",
    )
    if any(phrase in lowered for phrase in uploaded_phrases):
        return "uploaded"

    affirm_tokens = {"yes", "yeah", "yep", "haan", "han", "ji", "done", "already", "हाँ", "हां", "जी"}
    if token_set & affirm_tokens:
        return "uploaded"

    return None


def is_document_acknowledgment(user_text: str) -> bool:
    """Return True when the user acknowledges/answers document status without stalling."""
    cleaned = user_text.strip()
    if not cleaned:
        return False
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(cleaned)]
    if not tokens:
        return False
    early_topic = detect_early_topic(cleaned)
    if early_topic in ("cv_kit", "subsidy", "fees", "mentor") and "?" in cleaned:
        return False
    return bool(set(tokens) & _ACK_CONFIRMATION_WORDS) or len(tokens) >= 3


def is_closing_confirmation(user_text: str) -> bool:
    """Return True when user indicates they have no further questions or are ending the call."""
    cleaned = user_text.strip().lower()
    if not cleaned or "?" in cleaned:
        return False
    if detect_early_topic(cleaned) is not None:
        return False
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(cleaned)]
    if not tokens:
        return False
    if any(phrase in cleaned for phrase in _UNAMBIGUOUS_CLOSING_PHRASES):
        return True
    token_set = frozenset(tokens)
    if (
        len(tokens) <= 7
        and bool(token_set & _SHORT_CLOSING_CORE_TOKENS)
        and token_set <= _SHORT_CLOSING_ALLOWED_TOKENS
    ):
        return True
    return False


def is_explicit_call_ending(user_text: str) -> bool:
    """Return True only for explicit call-ending phrases (never bare 'no'/'nahi' or bare 'thank you')."""
    cleaned = user_text.strip().lower()
    if not cleaned or "?" in cleaned:
        return False
    return any(phrase in cleaned for phrase in _EXPLICIT_CALL_ENDING_PHRASES)


_NEUTRAL_LANG_TOKENS = frozenset(
    {
        "ok",
        "okay",
        "yes",
        "yeah",
        "yep",
        "no",
        "hi",
        "hello",
        "hey",
        "bye",
        "ji",
        "haan",
        "han",
        "hanji",
        "haanji",
        "hm",
        "hmm",
        "umm",
        "uh",
        "sure",
        "right",
        "correct",
        "please",
        "thanks",
        "thank",
        "you",
    }
)

_LATIN_HINDI_MARKERS = frozenset(
    {
        "main",
        "mein",
        "hoon",
        "hun",
        "hai",
        "hain",
        "nahi",
        "nahin",
        "kya",
        "kaun",
        "kaise",
        "kaisa",
        "kaisi",
        "mera",
        "meri",
        "mere",
        "aap",
        "aapka",
        "aapki",
        "kripya",
        "dhanyavaad",
        "shukriya",
        "bol",
        "raha",
        "rahi",
        "bata",
        "bataiye",
        "theek",
        "thik",
        "samajh",
        "galat",
        "baad",
        "ghar",
        "papa",
        "mummy",
        "bhai",
        "behen",
        "accha",
        "acha",
        "achha",
        "badhiya",
        "badiya",
        "bahut",
        "khush",
        "sab",
        "kuch",
        "tha",
        "thi",
        "chahiye",
        "karna",
        "karo",
        "hoga",
        "baat",
        "namaste",
        "hum",
        "mujhe",
        "humara",
        "hamara",
        "abhi",
        "bahar",
        "lagta",
    }
)

_ENGLISH_FUNCTION_WORDS = frozenset(
    {
        "i",
        "am",
        "is",
        "are",
        "was",
        "were",
        "the",
        "with",
        "for",
        "about",
        "my",
        "your",
        "please",
        "could",
        "would",
        "can",
        "have",
        "has",
        "very",
        "happy",
        "support",
        "help",
    }
)


def resolve_turn_language(
    user_text: str,
    *,
    current_language: str = "hi-IN",
    detected_language: str | None = None,
    language_confidence: float | None = None,
    student_name: str | None = None,
    min_confidence: float = 0.65,
) -> str:
    """Resolve active response language ('hi-IN' or 'en-IN') with sticky hysteresis."""
    sticky = "en-IN" if current_language == "en-IN" else "hi-IN"
    cleaned = user_text.strip()
    if not cleaned:
        return sticky


    if any("\u0900" <= ch <= "\u097f" for ch in cleaned):
        return "hi-IN"

    tokens = [tok.lower() for tok in _TOKEN_RE.findall(cleaned)]
    if not tokens:
        return sticky


    if any(tok in _LATIN_HINDI_MARKERS for tok in tokens):
        return "hi-IN"

    name_tokens = {
        part.lower()
        for part in (student_name or "").split()
        if len(part.strip()) >= 2
    }
    meaningful_tokens = [
        tok for tok in tokens if tok not in _NEUTRAL_LANG_TOKENS and tok not in name_tokens
    ]
    # Single-word acknowledgments, names alone, or neutral short phrases keep sticky language.
    if not meaningful_tokens:
        return sticky


    # Clear multi-word ASCII English sentence without Hindi/Hinglish markers overrides
    # contradictory STT hi-IN metadata (common in Saaras v4 codemix mode).
    if all(tok.isascii() for tok in tokens) and (
        len(meaningful_tokens) >= 3
        or (
            len(meaningful_tokens) >= 2
            and any(tok in _ENGLISH_FUNCTION_WORDS for tok in tokens)
        )
    ):
        return "en-IN"

    if detected_language is not None:
        norm_det = detected_language.strip().lower()
        confident = language_confidence is None or language_confidence >= min_confidence
        if confident:
            if norm_det.startswith("hi"):
                return "hi-IN"
            if norm_det.startswith("en") and (len(meaningful_tokens) >= 2 or len(tokens) >= 3):
                return "en-IN"
        return sticky

    return sticky


_BUSY_PHRASES = (
    "busy right now",
    "i am busy",
    "i'm busy",
    "am busy",
    "call me later",
    "call back later",
    "call later",
    "talk later",
    "not a good time",
    "in a meeting",
    "driving",
    "baad mein",
    "vyast",
    "व्यस्त",
    "बिज़ी",
    "बिजी",
    "बाद में कॉल",
    "शाम को कॉल",
    "सुबह कॉल",
    "दोपहर को कॉल",
    "कल कॉल",
)

_CALLBACK_DECLINE_PHRASES = (
    "no need",
    "don't call",
    "do not call",
    "not required",
    "no thanks",
    "skip",
    "mat karo",
    "mat kijiye",
    "रहने दो",
    "ज़रूरत नहीं",
    "जरूरत नहीं",
    "कॉल मत",
    "कॉल नहीं",
)

_CALLBACK_TIME_RE = re.compile(
    r"(?:\b\d{1,2}(?::\d{2})?\s*(?:am|pm|baje)\b|"
    r"\b(?:morning|afternoon|evening|night|tonight|tomorrow|weekend|"
    r"later|after\s+\d+\s*(?:min|mins|minute|minutes|hr|hrs|hour|hours))\b|"
    r"सुबह|दोपहर|शाम|रात|कल|बजे|घंटे|मिनट)",
    re.IGNORECASE,
)


def is_busy_student_response(user_text: str) -> bool:
    """Return True when the intended student indicates they are busy/requesting a callback.

    Explicit wrong-person phrases and third-party relations take precedence so a
    third party saying 'Aarav is busy' is never misclassified as busy-student.
    """
    cleaned = user_text.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    tokens = {tok.lower() for tok in _TOKEN_RE.findall(cleaned)}
    if tokens & _THIRD_PARTY_RELATION_TOKENS:
        return False
    if any(phrase in lowered for phrase in _WRONG_PERSON_PHRASES):
        return False
    return any(phrase in lowered for phrase in _BUSY_PHRASES)


def extract_callback_time(user_text: str) -> tuple[str | None, bool]:
    """Extract a requested callback time window or decline signal from `user_text`.

    Returns `(callback_time, declined)`.
    """
    cleaned = user_text.strip()
    if not cleaned:
        return None, False
    lowered = cleaned.lower()
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(cleaned)]
    if (
        tokens in (["no"], ["nahi"], ["nahin"], ["नहीं"])
        or any(phrase in lowered for phrase in _CALLBACK_DECLINE_PHRASES)
    ):
        return None, True
    if _CALLBACK_TIME_RE.search(cleaned):
        return cleaned, False
    return None, False


_AVAILABILITY_AFFIRMATIVE_TOKENS = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "sure",
        "ok",
        "okay",
        "fine",
        "please",
        "available",
        "free",
        "haan",
        "han",
        "hanji",
        "haanji",
        "ji",
        "bilkul",
        "boliye",
        "bataiye",
        "bataye",
        "kahiye",
        "हाँ",
        "हां",
        "जी",
        "बिल्कुल",
        "ठीक",
        "बोलिए",
        "बताइए",
        "कहिए",
    }
)

_AVAILABILITY_AFFIRMATIVE_PHRASES = (
    "go ahead",
    "have time",
    "have 5 minutes",
    "have five minutes",
    "can talk",
    "kar sakte",
    "kar sakta",
    "kar sakti",
    "baat kar",
    "कर सकते",
    "कर सकता",
    "कर सकती",
    "बात कर",
    "फ्री हूँ",
    "फ्री हूं",
)


def classify_availability_response(user_text: str) -> str:
    """Classify response to the 5-minute availability question.

    Returns one of ``"available"``, ``"busy"``, ``"wrong_person"``, or ``"unclear"``.
    """
    cleaned = user_text.strip()
    if not cleaned:
        return "unclear"

    lowered = cleaned.lower()
    tokens = {tok.lower() for tok in _TOKEN_RE.findall(cleaned)}

    if tokens & _THIRD_PARTY_RELATION_TOKENS:
        return "wrong_person"
    if any(phrase in lowered for phrase in _WRONG_PERSON_PHRASES):
        return "wrong_person"
    if is_busy_student_response(cleaned):
        return "busy"
    if "?" in cleaned:
        return "unclear"
    if any(phrase in lowered for phrase in _AVAILABILITY_AFFIRMATIVE_PHRASES):
        return "available"
    if tokens & _AVAILABILITY_AFFIRMATIVE_TOKENS:
        return "available"
    return "unclear"


_PHONE_EXTRACT_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]*)?([6-9]\d{4}[\s-]?\d{5})(?!\d)")
_EMAIL_EXTRACT_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

_CONTACT_NO_SIGNALS = (
    "no",
    "nahi",
    "nahin",
    "wrong",
    "galat",
    "change",
    "update",
    "incorrect",
    "not correct",
    "नहीं",
    "गलत",
    "बदल",
    "दूसरा",
)

_CONTACT_YES_TOKENS = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "correct",
        "right",
        "same",
        "ok",
        "okay",
        "haan",
        "han",
        "hanji",
        "haanji",
        "ji",
        "sahi",
        "theek",
        "thik",
        "bilkul",
        "हाँ",
        "हां",
        "जी",
        "सही",
        "ठीक",
        "बिल्कुल",
    }
)


def extract_phone_digits(text: str) -> str | None:
    """Extract a normalized 10-digit Indian phone number if present."""
    match = _PHONE_EXTRACT_RE.search(text.strip())
    if not match:
        return None
    digits = re.sub(r"\D", "", match.group(1))
    return digits if len(digits) == 10 else None


def extract_email_address(text: str) -> str | None:
    """Extract an email address from `text` if present."""
    match = _EMAIL_EXTRACT_RE.search(text.strip())
    return match.group(0) if match else None


def format_digits_for_speech(digits: str) -> str:
    """Format digits with spaces so TTS speaks them digit-by-digit."""
    return " ".join(ch for ch in digits if ch.isdigit())


def format_email_for_speech(email: str) -> str:
    """Format an email address letter-by-letter so TTS reads it clearly."""
    parts: list[str] = []
    for ch in email.strip():
        if ch == "@":
            parts.append("at")
        elif ch == ".":
            parts.append("dot")
        else:
            parts.append(ch)
    return " ".join(parts)


def classify_contact_confirmation(user_text: str) -> str:
    """Classify a contact-verification response as ``'yes'``, ``'no'``, or ``'unclear'``."""
    cleaned = user_text.strip()
    if not cleaned:
        return "unclear"
    lowered = cleaned.lower()
    if any(sig in lowered for sig in _CONTACT_NO_SIGNALS):
        return "no"
    tokens = {tok.lower() for tok in _TOKEN_RE.findall(cleaned)}
    if tokens & _CONTACT_YES_TOKENS:
        return "yes"
    return "unclear"
