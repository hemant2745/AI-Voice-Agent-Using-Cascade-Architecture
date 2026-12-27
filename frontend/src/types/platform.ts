export type ProviderCategory = "llm" | "stt" | "tts" | "telephony";

export type DateRangePreset = "today" | "7d" | "30d" | "custom";

export interface AgentFieldSpec {
  key: string;
  label: string;
  required: boolean;
  description: string;
}

export interface Agent {
  id: string;
  aliases: string[];
  displayName: string;
  modeLabel: string;
  description: string;
  agentType: "specialized" | "generic";
  adapterName: string;
  status: "active" | "paused";
  isProduction: boolean;
  promptId: string;
  promptSource: string;
  promptVersion: string;
  llmProvider: string;
  llmModel: string;
  sttProvider: string;
  sttModel: string;
  ttsProvider: string;
  ttsModel: string;
  voiceName: string;
  ttsPace: number;
  languageMode: string;
  maxOutputTokens: number | null;
  totalCalls: number;
  successRatePercent: number;
  avgDurationSeconds: number;
  lastActivityAt: string;
  openingMessage: string;
  workflowStages: string[];
  securityGates: string[];
  requiredStudentFields: AgentFieldSpec[];
  optionalStudentFields: AgentFieldSpec[];
  summarySupported: boolean;
  summarySchema: string | null;
  dependencies: string[];
}

export interface Provider {
  key: string;
  name: string;
  category: ProviderCategory;
  supportedModels: string[];
  supportedVoices: string[];
  supportedLanguages: string[];
  integrationStatus: "cascade_ready" | "planned_future";
  walletBalanceSupported: boolean;
  description: string;
}

export interface ProviderTestResult {
  ok: boolean;
  latencyMs: number;
  message: string;
  checkedAt: string;
}

export interface ProviderProfile {
  id: string;
  category: ProviderCategory;
  providerKey: string;
  providerName: string;
  profileName: string;
  maskedApiKey: string;
  model: string;
  voice: string;
  language: string;
  status: "active" | "inactive";
  isDefault: boolean;
  endpointUrl: string;
  extraSettings: Record<string, string | number | boolean>;
  lastTestedAt: string | null;
  lastTestResult: ProviderTestResult | null;
}

export interface AddProviderProfileInput {
  category: ProviderCategory;
  providerKey: string;
  providerName: string;
  profileName: string;
  /** Transient raw API key passed directly to backend POST; never persisted in client state. */
  apiKey?: string;
  maskedApiKey?: string;
  model: string;
  voice: string;
  language: string;
  status: "active" | "inactive";
  isDefault: boolean;
  endpointUrl: string;
  extraSettings: Record<string, string | number | boolean>;
}

export interface UpdateProviderProfilePatch {
  profileName?: string;
  /** Transient raw API key passed to backend PUT only when rotating credential; omit to retain existing key. */
  apiKey?: string;
  model?: string;
  voice?: string;
  language?: string;
  status?: "active" | "inactive";
  isDefault?: boolean;
  endpointUrl?: string;
  extraSettings?: Record<string, string | number | boolean>;
}

export interface PromptVersion {
  version: string;
  status: "draft" | "published" | "archived";
  content: string;
  updatedAt: string;
  updatedBy: string;
  changeNote: string;
}

export type PromptCategory =
  | "System Prompt"
  | "Conversation Prompt"
  | "Opening Message"
  | "Summary Prompt"
  | "Agent Instructions";

export interface Prompt {
  id: string;
  name: string;
  agentId: string;
  agentName: string;
  category: PromptCategory;
  version: string;
  lastUpdated: string;
  status: "draft" | "published";
  content: string;
  versions: PromptVersion[];
}

export type StudentCallStatus =
  | "pending"
  | "called"
  | "completed"
  | "failed"
  | "wrong_person"
  | "callback_scheduled";

export type AgentFieldType =
  | "text"
  | "phone"
  | "email"
  | "number"
  | "boolean"
  | "dropdown"
  | "multi_select"
  | "date"
  | "long_text"
  | "url"
  | "university_selector"
  | "course_selector";

export interface FieldSchema {
  key: string;
  label: string;
  field_type: AgentFieldType;
  required: boolean;
  group: string;
  placeholder: string;
  help_text: string;
  default_value: unknown;
  nullable: boolean;
  sensitive: boolean;
  never_speak_tts: boolean;
  allow_custom: boolean;
  options: string[];
  aliases: string[];
  show_in_table: boolean;
}

export interface AgentStudentSchema {
  agent_key: string;
  display_name: string;
  schema_version: string;
  description: string;
  required_fields: string[];
  optional_fields: string[];
  fields: FieldSchema[];
}

export interface StudentAgentProfile {
  id?: string | null;
  student_id: string;
  agent_key: string;
  schema_version: string;
  profile_data: Record<string, unknown>;
  is_complete: boolean;
  missing_required_fields: string[];
  created_at?: string | null;
  updated_at?: string | null;
}

export interface Student {
  id: string;
  studentName: string;
  phoneNumber: string;
  email: string;
  course: string;
  university: string;
  qualification: string;
  specialization: string;
  campaignId: string | null;
  campaignName: string;
  agentId: string;
  callStatus: StudentCallStatus;
  lastCallDate: string | null;
  additionalData?: Record<string, unknown>;
  agentProfiles?: Record<string, StudentAgentProfile>;
}

export interface CampaignStudentValidationItem {
  student_id: string;
  student_name: string;
  phone_number_masked: string;
  valid: boolean;
  missing_required_fields: string[];
  missing_field_labels: string[];
  errors: string[];
  effective_data: Record<string, unknown>;
}

export interface CampaignStudentsValidateResponse {
  agent_key: string;
  schema_version: string;
  all_valid: boolean;
  valid_count: number;
  invalid_count: number;
  results: CampaignStudentValidationItem[];
}

export interface StudentImportPreviewRow {
  row_number: number;
  valid: boolean;
  is_duplicate: boolean;
  missing_required_fields: string[];
  errors: string[];
  normalized_preview: Record<string, unknown>;
}

export interface StudentImportPreviewResponse {
  filename: string;
  agent_key?: string | null;
  headers: string[];
  suggested_mapping: Record<string, string>;
  applied_mapping: Record<string, string>;
  total_rows: number;
  valid_rows: number;
  duplicate_rows: number;
  invalid_rows: number;
  rows: StudentImportPreviewRow[];
}

export type CampaignStatus =
  | "draft"
  | "scheduled"
  | "running"
  | "paused"
  | "stopped"
  | "completed";

export interface CampaignConfigSnapshot {
  capturedAt: string;
  agentId: string;
  agentName: string;
  promptId: string;
  promptName: string;
  promptVersion: string;
  promptContent: string;
  llmProfileId: string;
  llmProfileName: string;
  sttProfileId: string;
  sttProfileName: string;
  ttsProfileId: string;
  ttsProfileName: string;
  telephonyProfileId: string | null;
  telephonyProfileName: string;
  studentFieldSchemaVersion?: string;
  studentFieldSchemaSnapshot?: AgentStudentSchema;
}

export interface Campaign {
  id: string;
  name: string;
  description: string;
  agentId: string;
  agentName: string;
  totalStudents: number;
  completedCalls: number;
  pendingCalls: number;
  failedCalls: number;
  status: CampaignStatus;
  scheduledTime: string;
  createdAt: string;
  estimatedExpenditureInr: number;
  configSnapshot: CampaignConfigSnapshot;
}

export type CallOutcomeStatus =
  | "completed_verified"
  | "completed"
  | "failed"
  | "wrong_person"
  | "interrupted"
  | "no_answer";

export interface TranscriptTurn {
  turn: number;
  speaker: "student" | "sara";
  text: string;
  timestamp: string;
  stage?: string;
  privacyBlocked?: boolean;
}

export interface CallProviderUsage {
  llmProvider: string;
  llmModel: string;
  inputTokens: number;
  outputTokens: number;
  sttProvider: string;
  sttSeconds: number;
  ttsProvider: string;
  ttsBilledChars: number;
  telephonyProvider: string;
  telephonyBillableMinutes: number;
  llmCostInr: number;
  sttCostInr: number;
  ttsCostInr: number;
  telephonyCostInr: number;
}

export interface CallRecord {
  callId: string;
  studentName: string;
  maskedPhone: string;
  agentId: string;
  agentName: string;
  campaignId: string;
  campaignName: string;
  startTime: string;
  durationSeconds: number;
  status: CallOutcomeStatus;
  identityVerified: boolean;
  estimatedCostInr: number;
  providerUsage: CallProviderUsage;
  transcript: TranscriptTurn[];
  summary: {
    overview: string;
    outcome: string;
    followUpRequired: boolean;
    followUpDetails: string | null;
    keyPoints: string[];
  };
}

export type UsageCostStatus = "known_zero" | "calculated" | "unknown";

export interface UsageRecord {
  id: string;
  providerKey: string;
  providerName: string;
  serviceType: "LLM" | "STT" | "TTS" | "Telephony";
  modelOrVoice: string;
  usageQuantity: number;
  usageUnit: string;
  costStatus: UsageCostStatus;
  estimatedCostInr: number | null;
  usagePeriod: string;
  date: string;
}

export interface DailyExpenditurePoint {
  date: string;
  label: string;
  llmInr: number;
  sttInr: number;
  ttsInr: number;
  telephonyInr: number;
  totalInr: number;
  callsCount: number;
  successfulCalls: number;
  failedCalls: number;
}

export interface ProviderWalletStatus {
  providerKey: string;
  providerName: string;
  category: ProviderCategory;
  connectionStatus: "unavailable_demo" | "not_connected";
  walletBalanceInr: number | null;
  unpricedUsageCount?: number;
  note: string;
}

export interface BillingSummary {
  isSimulated: true;
  currency: "INR";
  unpricedUsageCount: number;
  unpricedByServiceType?: Record<string, number>;
  remainingBudgetIsReliable: boolean;
  budgetReliabilityNote: string | null;
  budget: {
    allocatedBudgetInr: number;
    estimatedSpentInr: number;
    invoicedSpentInr: number | null;
    remainingBudgetInr: number;
    utilizationPercent: number;
  };
  estimatedBreakdown: {
    llmCostInr: number;
    sttCostInr: number;
    ttsCostInr: number;
    telephonyCostInr: number;
    totalEstimatedCostInr: number;
  };
  efficiencyMetrics: {
    costPerCallInr: number;
    costPerMinuteInr: number;
    totalBillableMinutes: number;
    totalSimulatedCalls: number;
  };
  dailySeries: DailyExpenditurePoint[];
  providerBalances: ProviderWalletStatus[];
}

export interface PlatformSettings {
  platformName: string;
  organization: string;
  demoMode: true;
  defaultLlmProfileId: string;
  defaultSttProfileId: string;
  defaultTtsProfileId: string;
  defaultTelephonyProfileId: string;
  defaultLanguage: string;
  defaultTimezone: string;
  defaultMaxAttempts: number;
  defaultRetryIntervalMinutes: number;
  callingWindowStart: string;
  callingWindowEnd: string;
  concurrencyStatus: "not_configured" | "pending_backend";
  concurrencyPlaceholderLimit: number | null;
  concurrencyNote: string;
}

export interface PlaygroundSessionCreatePayload {
  agent_id?: string | null;
  agent_key?: string | null;
  student_data: Record<string, unknown>;
  llm_profile_id?: string | null;
  stt_profile_id?: string | null;
  tts_profile_id?: string | null;
  prompt_id?: string | null;
  prompt_version_id?: string | null;
}

export interface PlaygroundSessionResponse {
  session_id: string;
  ws_url: string;
  ws_token: string;
  expires_in_seconds: number;
  max_session_seconds: number;
  sample_rate_hz: number;
  frame_duration_ms: number;
  agent_id: string;
  agent_key: string;
  agent_display_name: string;
  normalized_student: Record<string, unknown>;
  active_session_count: number;
  max_concurrent_sessions: number;
}

export type PlaygroundConnectionStatus =
  | "idle"
  | "requesting_mic"
  | "connecting"
  | "connected"
  | "ending"
  | "ended"
  | "error";

export type PlaygroundAgentState =
  | "idle"
  | "listening"
  | "speaking"
  | "interrupted";

export interface PlaygroundTranscriptItem {
  id: string;
  turnNumber: number;
  speaker: string;
  text: string;
  workflowStage: string | null;
  responseSource: string;
  interrupted: boolean;
  privacyBlocked: boolean;
  timestampMs: number;
}

