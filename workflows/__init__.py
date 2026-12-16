"""Post-admission workflow domain models, prompt builder, and state engine."""

from workflows.context_builder import build_turn_system_instruction
from workflows.models import (
    CVKitInfo,
    DocumentItem,
    DocumentStatus,
    FeedbackSentiment,
    FeedbackSummary,
    MentorInfo,
    PostAdmissionStage,
    StudentContext,
    StudentContextValidationError,
    SubsidyInfo,
    WorkflowSessionState,
    WorkflowTurnDirective,
)
from workflows.post_admission import PostAdmissionWorkflow
from workflows.stages import (
    ALLOWED_WORKFLOW_TRANSITIONS,
    InvalidWorkflowTransitionError,
    classify_identity_response,
    detect_early_topic,
    extract_feedback_from_text,
    transition_stage,
)

__all__ = [
    "ALLOWED_WORKFLOW_TRANSITIONS",
    "CVKitInfo",
    "DocumentItem",
    "DocumentStatus",
    "FeedbackSentiment",
    "FeedbackSummary",
    "InvalidWorkflowTransitionError",
    "MentorInfo",
    "PostAdmissionStage",
    "PostAdmissionWorkflow",
    "StudentContext",
    "StudentContextValidationError",
    "SubsidyInfo",
    "WorkflowSessionState",
    "WorkflowTurnDirective",
    "build_turn_system_instruction",
    "classify_identity_response",
    "detect_early_topic",
    "extract_feedback_from_text",
    "transition_stage",
]
