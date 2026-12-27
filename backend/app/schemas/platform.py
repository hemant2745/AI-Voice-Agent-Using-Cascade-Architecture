from __future__ import annotations

from datetime import datetime
from typing import Any, Generic, Literal, TypeVar
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class PaginatedResponse(BaseModel, Generic[T]):
    items: list[T]
    total: int
    page: int
    page_size: int


class DependencyHealth(BaseModel):
    status: Literal["healthy", "degraded", "unhealthy"]
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    environment: str
    database: DependencyHealth
    redis: DependencyHealth
    worker: DependencyHealth | None = None
    timestamp: datetime


class AgentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    agent_key: str
    display_name: str
    description: str
    agent_type: str
    source_directory: str
    is_active: bool
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class AgentConfigurationOut(BaseModel):
    agent_id: UUID
    agent_key: str
    display_name: str
    configuration: dict[str, Any]


class FieldSchemaOut(BaseModel):
    key: str
    label: str
    field_type: str
    required: bool = False
    group: str = "Agent Context"
    placeholder: str = ""
    help_text: str = ""
    default_value: Any = None
    nullable: bool = True
    sensitive: bool = False
    never_speak_tts: bool = False
    allow_custom: bool = False
    options: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    show_in_table: bool = False


class AgentStudentSchemaOut(BaseModel):
    agent_key: str
    display_name: str
    schema_version: str
    description: str
    required_fields: list[str]
    optional_fields: list[str]
    fields: list[FieldSchemaOut]


class ProviderProfileCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=160)
    provider_type: Literal["llm", "stt", "tts", "telephony"]
    provider_name: str = Field(..., min_length=2, max_length=80)
    model_name: str = Field(default="", max_length=120)
    voice_name: str | None = Field(default=None, max_length=120)
    configuration: dict[str, Any] = Field(default_factory=dict)
    api_key: str | None = Field(default=None, max_length=512)
    is_default: bool = False
    is_active: bool = True


class ProviderProfileUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=160)
    model_name: str | None = Field(default=None, max_length=120)
    voice_name: str | None = Field(default=None, max_length=120)
    configuration: dict[str, Any] | None = None
    api_key: str | None = Field(default=None, max_length=512)
    is_default: bool | None = None
    is_active: bool | None = None


class ProviderProfileOut(BaseModel):
    id: UUID
    name: str
    provider_type: str
    provider_name: str
    model_name: str
    voice_name: str | None
    configuration: dict[str, Any]
    has_credentials: bool
    masked_credential: str
    is_default: bool
    is_active: bool
    created_at: datetime
    updated_at: datetime


class ProviderTestOut(BaseModel):
    provider_id: UUID
    provider_name: str
    provider_type: str
    simulated: bool = True
    ok: bool
    latency_ms: int
    message: str
    checked_at: datetime


class PromptCreate(BaseModel):
    agent_id: UUID
    prompt_name: str = Field(..., min_length=2, max_length=180)
    prompt_category: str = Field(default="System Prompt", max_length=64)
    prompt_content: str = Field(..., min_length=5)
    change_note: str = Field(default="Initial draft", max_length=255)
    created_by: str = Field(default="operator", max_length=120)
    publish_immediately: bool = False


class PromptUpdate(BaseModel):
    prompt_name: str | None = Field(default=None, min_length=2, max_length=180)
    prompt_category: str | None = Field(default=None, max_length=64)
    prompt_content: str = Field(..., min_length=5)
    change_note: str = Field(default="Saved draft", max_length=255)
    created_by: str = Field(default="operator", max_length=120)


class PromptPublishRequest(BaseModel):
    prompt_content: str | None = None
    change_note: str = Field(default="Published version", max_length=255)
    created_by: str = Field(default="operator", max_length=120)


class PromptVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    prompt_id: UUID
    version_number: int
    prompt_content: str
    status: str
    change_note: str
    created_by: str
    created_at: datetime


class PromptOut(BaseModel):
    id: UUID
    agent_id: UUID
    agent_key: str | None = None
    agent_name: str | None = None
    prompt_name: str
    prompt_category: str
    current_version: int
    is_active: bool
    latest_status: str
    latest_content: str
    created_at: datetime
    updated_at: datetime


class StudentAgentProfileOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID | None = None
    student_id: UUID
    agent_key: str
    schema_version: str = "4e.1"
    profile_data: dict[str, Any] = Field(default_factory=dict)
    is_complete: bool = False
    missing_required_fields: list[str] = Field(default_factory=list)
    created_at: datetime | None = None
    updated_at: datetime | None = None


class StudentAgentProfileUpsert(BaseModel):
    profile_data: dict[str, Any] = Field(default_factory=dict)
    strict_required: bool = False


class StudentCreate(BaseModel):
    student_name: str = Field(..., min_length=1, max_length=160)
    phone_number: str = Field(..., min_length=10, max_length=32)
    email: str | None = Field(default=None, max_length=255)
    course: str | None = Field(default=None, max_length=160)
    university: str | None = Field(default=None, max_length=180)
    qualification: str | None = Field(default=None, max_length=120)
    additional_data: dict[str, Any] = Field(default_factory=dict)
    agent_key: str | None = Field(default=None, max_length=80)
    agent_data: dict[str, Any] = Field(default_factory=dict)
    strict_validation: bool = True


class StudentUpdate(BaseModel):
    student_name: str | None = Field(default=None, min_length=1, max_length=160)
    phone_number: str | None = Field(default=None, min_length=10, max_length=32)
    email: str | None = Field(default=None, max_length=255)
    course: str | None = Field(default=None, max_length=160)
    university: str | None = Field(default=None, max_length=180)
    qualification: str | None = Field(default=None, max_length=120)
    additional_data: dict[str, Any] | None = None
    agent_key: str | None = Field(default=None, max_length=80)
    agent_data: dict[str, Any] | None = None
    strict_validation: bool = True


class StudentOut(BaseModel):
    id: UUID
    student_name: str
    phone_number_masked: str
    phone_last4: str
    email: str | None
    course: str | None
    university: str | None
    qualification: str | None
    additional_data: dict[str, Any]
    agent_profiles: dict[str, StudentAgentProfileOut] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class StudentValidationRequest(BaseModel):
    agent_key: str = Field(..., min_length=1, max_length=80)
    payload: dict[str, Any] = Field(default_factory=dict)
    strict_required: bool = True


class StudentValidationResponse(BaseModel):
    agent_key: str
    schema_version: str
    valid: bool
    normalized_data: dict[str, Any]
    missing_required_fields: list[str]
    errors: list[str]


class ImportRowError(BaseModel):
    row_number: int
    reason: str
    raw_preview: dict[str, Any]


class StudentImportPreviewRow(BaseModel):
    row_number: int
    valid: bool
    is_duplicate: bool
    missing_required_fields: list[str]
    errors: list[str]
    normalized_preview: dict[str, Any]


class StudentImportPreviewResponse(BaseModel):
    filename: str
    agent_key: str | None = None
    headers: list[str]
    suggested_mapping: dict[str, str]
    applied_mapping: dict[str, str]
    total_rows: int
    valid_rows: int
    duplicate_rows: int
    invalid_rows: int
    rows: list[StudentImportPreviewRow]


class StudentImportResult(BaseModel):
    filename: str
    agent_key: str | None = None
    total_rows: int
    inserted: int
    updated: int = 0
    skipped: int
    duplicate: int
    invalid: int
    errors: list[ImportRowError]
    inserted_student_ids: list[UUID]


class CampaignStudentsValidateRequest(BaseModel):
    agent_id: UUID | None = None
    agent_key: str | None = None
    student_ids: list[UUID] = Field(..., min_length=1)


class CampaignStudentValidationItem(BaseModel):
    student_id: UUID
    student_name: str
    phone_number_masked: str
    valid: bool
    missing_required_fields: list[str]
    missing_field_labels: list[str]
    errors: list[str]
    effective_data: dict[str, Any]


class CampaignStudentsValidateResponse(BaseModel):
    agent_key: str
    schema_version: str
    all_valid: bool
    valid_count: int
    invalid_count: int
    results: list[CampaignStudentValidationItem]


class CampaignCreate(BaseModel):
    campaign_name: str = Field(..., min_length=3, max_length=200)
    description: str = Field(default="", max_length=1000)
    agent_id: UUID
    student_ids: list[UUID] = Field(..., min_length=1)
    llm_profile_id: UUID
    stt_profile_id: UUID
    tts_profile_id: UUID
    telephony_profile_id: UUID | None = None
    prompt_id: UUID
    prompt_version_id: UUID | None = None
    prompt_override_content: str | None = None
    scheduled_at: datetime | None = None
    created_by: str = Field(default="operator", max_length=120)
    settings_override: dict[str, Any] = Field(default_factory=dict)


class CampaignUpdate(BaseModel):
    campaign_name: str | None = Field(default=None, min_length=3, max_length=200)
    description: str | None = None
    scheduled_at: datetime | None = None


class CampaignSnapshotOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    campaign_id: UUID
    provider_configuration_snapshot: dict[str, Any]
    prompt_configuration_snapshot: dict[str, Any]
    campaign_settings_snapshot: dict[str, Any]
    created_at: datetime


class CampaignOut(BaseModel):
    id: UUID
    campaign_name: str
    description: str
    agent_id: UUID
    agent_name: str | None = None
    status: str
    scheduled_at: datetime | None
    created_by: str
    total_students: int
    completed_calls: int
    failed_calls: int
    pending_calls: int
    created_at: datetime
    updated_at: datetime
    snapshot: CampaignSnapshotOut | None = None


class CallOut(BaseModel):
    id: UUID
    campaign_id: UUID | None
    agent_id: UUID
    agent_name: str | None = None
    student_id: UUID | None
    student_name: str | None = None
    phone_masked: str | None = None
    external_call_id: str | None
    call_status: str
    started_at: datetime | None
    ended_at: datetime | None
    duration_seconds: int
    transcript: list[dict[str, Any]]
    summary: dict[str, Any] | None
    estimated_cost_inr: float
    created_at: datetime
    updated_at: datetime


class BudgetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    budget_name: str
    allocated_amount_inr: float
    effective_from: datetime
    effective_until: datetime | None
    is_active: bool
    created_at: datetime


class UsageRecordOut(BaseModel):
    id: UUID
    provider_profile_id: UUID | None
    provider_name: str | None = None
    model_name: str | None = None
    campaign_id: UUID | None
    call_id: UUID | None
    service_type: str
    usage_quantity: float
    usage_unit: str
    usage_metadata: dict[str, Any] | None = None
    cost_status: Literal["known_zero", "calculated", "unknown"] = "unknown"
    estimated_cost_inr: float | None = None
    invoiced_cost_inr: float | None
    usage_timestamp: datetime


class ProviderBillingStatusOut(BaseModel):
    provider_profile_id: UUID
    provider_name: str
    provider_type: str
    estimated_cost_inr: float
    unpriced_usage_count: int = 0
    known_zero_usage_count: int = 0
    calculated_usage_count: int = 0
    invoiced_cost_inr: float | None
    actual_wallet_balance_inr: float | None = None
    wallet_status: Literal["unavailable_not_connected"] = "unavailable_not_connected"
    wallet_note: str = "Provider wallet balance unavailable until live Phase 5 integration."


class BillingSummaryOut(BaseModel):
    currency: Literal["INR"] = "INR"
    allocated_budget_inr: float
    estimated_expenditure_inr: float
    invoiced_expenditure_inr: float | None
    remaining_allocated_budget_inr: float
    utilization_percent: float
    by_service_type_inr: dict[str, float]
    unpriced_usage_count: int = 0
    unpriced_by_service_type: dict[str, int] = Field(default_factory=dict)
    remaining_budget_is_reliable: bool = True
    budget_reliability_note: str | None = None
    wallet_balance_status: Literal["unavailable_not_connected"] = "unavailable_not_connected"


class PlatformSettingsPayload(BaseModel):
    organization: str = "College Vidya"
    platform_name: str = "College Vidya AI Voice Calling Platform"
    default_llm_profile_id: str | None = None
    default_stt_profile_id: str | None = None
    default_tts_profile_id: str | None = None
    default_telephony_profile_id: str | None = None
    default_language: str = "auto"
    default_timezone: str = "Asia/Kolkata"
    default_max_attempts: int = Field(default=3, ge=1, le=10)
    default_retry_interval_minutes: int = Field(default=60, ge=5, le=1440)
    calling_window_start: str = "09:30"
    calling_window_end: str = "20:00"
    concurrency_status: str = "not_configured"


class PlaygroundSessionCreateRequest(BaseModel):
    agent_id: str | None = None
    agent_key: str | None = None
    student_data: dict[str, Any] = Field(default_factory=dict)
    llm_profile_id: UUID | None = None
    stt_profile_id: UUID | None = None
    tts_profile_id: UUID | None = None
    prompt_id: UUID | None = None
    prompt_version_id: UUID | None = None


class PlaygroundSessionCreateResponse(BaseModel):
    session_id: str
    ws_url: str
    ws_token: str
    expires_in_seconds: int
    max_session_seconds: int
    sample_rate_hz: int
    frame_duration_ms: int
    agent_id: str
    agent_key: str
    agent_display_name: str
    normalized_student: dict[str, Any]
    active_session_count: int
    max_concurrent_sessions: int


class PlaygroundSessionDeleteResponse(BaseModel):
    session_id: str
    closed: bool
    detail: str

