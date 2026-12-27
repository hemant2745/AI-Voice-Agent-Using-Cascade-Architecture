import { FALLBACK_AGENT_SCHEMAS } from "@/data/agentSchemas";
import { INITIAL_AGENTS } from "@/data/agents";
import { INITIAL_BILLING_SUMMARY, INITIAL_USAGE_RECORDS } from "@/data/billing";
import { INITIAL_CALL_HISTORY } from "@/data/calls";
import { INITIAL_CAMPAIGNS } from "@/data/campaigns";
import { INITIAL_PROMPTS } from "@/data/prompts";
import { INITIAL_PROVIDER_PROFILES, PROVIDER_CATALOG } from "@/data/providers";
import { INITIAL_PLATFORM_SETTINGS } from "@/data/settings";
import { INITIAL_STUDENTS } from "@/data/students";
import { apiRequest } from "@/services/apiClient";
import type {
  Agent,
  AgentStudentSchema,
  BillingSummary,
  CallRecord,
  Campaign,
  CampaignStudentsValidateResponse,
  DateRangePreset,
  PlatformSettings,
  PlaygroundSessionCreatePayload,
  PlaygroundSessionResponse,
  Prompt,
  Provider,
  ProviderCategory,
  ProviderProfile,
  Student,
  StudentAgentProfile,
  StudentImportPreviewResponse,
  UsageRecord,
} from "@/types/platform";

const clone = <T,>(value: T): T => JSON.parse(JSON.stringify(value)) as T;

interface BackendPaginated<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
}

interface BackendHealth {
  status: string;
  environment: string;
  database: { status: string; detail: string };
  redis: { status: string; detail: string };
}

interface BackendAgent {
  id: string;
  agent_key: string;
  display_name: string;
  description: string;
  agent_type: "specialized" | "generic";
  source_directory: string;
  is_active: boolean;
  metadata: Record<string, unknown>;
  updated_at: string;
}

interface BackendProvider {
  id: string;
  name: string;
  provider_type: ProviderCategory;
  provider_name: string;
  model_name: string;
  voice_name: string | null;
  configuration: Record<string, string | number | boolean>;
  has_credentials: boolean;
  masked_credential: string;
  is_default: boolean;
  is_active: boolean;
}

interface BackendPrompt {
  id: string;
  agent_id: string;
  agent_key: string | null;
  agent_name: string | null;
  prompt_name: string;
  prompt_category: string;
  current_version: number;
  is_active: boolean;
  latest_status: "draft" | "published";
  latest_content: string;
  updated_at: string;
}

interface BackendPromptVersion {
  id: string;
  prompt_id: string;
  version_number: number;
  prompt_content: string;
  status: "draft" | "published" | "archived";
  change_note: string;
  created_by: string;
  created_at: string;
}

interface BackendStudent {
  id: string;
  student_name: string;
  phone_number_masked: string;
  phone_last4: string;
  email: string | null;
  course: string | null;
  university: string | null;
  qualification: string | null;
  additional_data: Record<string, unknown>;
  agent_profiles?: Record<string, StudentAgentProfile>;
  created_at: string;
}

interface BackendCampaign {
  id: string;
  campaign_name: string;
  description: string;
  agent_id: string;
  agent_name: string | null;
  status: Campaign["status"];
  scheduled_at: string | null;
  total_students: number;
  completed_calls: number;
  failed_calls: number;
  pending_calls: number;
  created_at: string;
  snapshot: {
    id: string;
    campaign_id: string;
    created_at: string;
    provider_configuration_snapshot: {
      llm?: { profile_id?: string; name?: string } | null;
      stt?: { profile_id?: string; name?: string } | null;
      tts?: { profile_id?: string; name?: string } | null;
      telephony?: { profile_id?: string; name?: string } | null;
    };
    prompt_configuration_snapshot: {
      prompt_id?: string;
      prompt_name?: string;
      version_number?: number | null;
      prompt_content?: string;
    };
    campaign_settings_snapshot: {
      agent_key?: string;
      agent_display_name?: string;
      student_field_schema_version?: string;
      student_field_schema_snapshot?: AgentStudentSchema;
    };
  } | null;
}

interface BackendCall {
  id: string;
  campaign_id: string | null;
  agent_id: string;
  agent_name: string | null;
  student_name: string | null;
  phone_masked: string | null;
  call_status: CallRecord["status"];
  started_at: string | null;
  duration_seconds: number;
  transcript: Array<{
    turn?: number;
    speaker?: "student" | "sara";
    text?: string;
    timestamp?: string;
    stage?: string;
  }>;
  summary: {
    overview?: string;
    outcome?: string;
    followUpRequired?: boolean;
    followUpDetails?: string | null;
    keyPoints?: string[];
  } | null;
  estimated_cost_inr: number;
  created_at: string;
}

interface BackendBillingSummary {
  currency: "INR";
  allocated_budget_inr: number;
  estimated_expenditure_inr: number;
  invoiced_expenditure_inr: number | null;
  remaining_allocated_budget_inr: number;
  utilization_percent: number;
  by_service_type_inr: {
    llm?: number;
    stt?: number;
    tts?: number;
    telephony?: number;
  };
  unpriced_usage_count?: number;
  unpriced_by_service_type?: Record<string, number>;
  remaining_budget_is_reliable?: boolean;
  budget_reliability_note?: string | null;
}

interface BackendUsageItem {
  id: string;
  provider_profile_id: string | null;
  provider_name: string | null;
  model_name?: string | null;
  service_type: "llm" | "stt" | "tts" | "telephony";
  usage_quantity: number;
  usage_unit: string;
  cost_status?: "known_zero" | "calculated" | "unknown";
  estimated_cost_inr: number | null;
  usage_timestamp: string;
}

interface BackendProviderBalance {
  provider_profile_id: string;
  provider_name: string;
  provider_type: ProviderCategory;
  unpriced_usage_count?: number;
  actual_wallet_balance_inr: number | null;
  wallet_note: string;
}

export interface BackendImportResponse {
  filename: string;
  agent_key?: string | null;
  total_rows: number;
  inserted: number;
  updated?: number;
  skipped: number;
  duplicate: number;
  invalid: number;
  errors: Array<{ row_number: number; reason: string; raw_preview?: Record<string, unknown> }>;
  inserted_student_ids: string[];
}

const DEMO_META_MAP = new Map(INITIAL_AGENTS.map((a) => [a.id, a]));

function mapBackendAgent(row: BackendAgent): Agent {
  const ref = DEMO_META_MAP.get(row.agent_key);
  const meta = row.metadata || {};
  const contextFields = Array.isArray(meta.context_fields)
    ? (meta.context_fields as string[])
    : [];

  return {
    id: row.agent_key,
    aliases: Array.isArray(meta.aliases) ? (meta.aliases as string[]) : ref?.aliases ?? [],
    displayName: row.display_name,
    modeLabel: String(meta.mode_label || ref?.modeLabel || row.agent_key),
    description: row.description,
    agentType: row.agent_type,
    adapterName: String(meta.role_adapter || ref?.adapterName || "generic"),
    status: row.is_active ? "active" : "paused",
    isProduction: true,
    promptId: ref?.promptId ?? "",
    promptSource: row.source_directory,
    promptVersion: "v1",
    llmProvider: ref?.llmProvider ?? "Configured via Profile",
    llmModel: ref?.llmModel ?? "gemini-3.5-flash-lite",
    sttProvider: ref?.sttProvider ?? "Sarvam AI",
    sttModel: ref?.sttModel ?? "saaras:v4",
    ttsProvider: ref?.ttsProvider ?? "Sarvam AI",
    ttsModel: ref?.ttsModel ?? "bulbul:v4-flash",
    voiceName: String(meta.tts_speaker || ref?.voiceName || "aparna_hi_customer"),
    ttsPace: Number(meta.tts_pace ?? ref?.ttsPace ?? 1.0),
    languageMode: String(meta.tts_language_mode || ref?.languageMode || "auto"),
    maxOutputTokens: (meta.max_output_tokens as number | null) ?? null,
    totalCalls: 0,
    successRatePercent: 0,
    avgDurationSeconds: 0,
    lastActivityAt: row.updated_at,
    openingMessage: String(meta.opening_greeting || ref?.openingMessage || ""),
    workflowStages: ref?.workflowStages ?? [],
    securityGates: ref?.securityGates ?? ["Python security gates active"],
    requiredStudentFields:
      FALLBACK_AGENT_SCHEMAS[row.agent_key]?.fields
        .filter((f) => f.required)
        .map((f) => ({
          key: f.key,
          label: f.label,
          required: true,
          description: f.help_text || `${f.label} (${f.field_type})`,
        })) ??
      ref?.requiredStudentFields ?? [
        {
          key: contextFields[0] || "student_name",
          label: "Student Name",
          required: true,
          description: "Primary caller name",
        },
      ],
    optionalStudentFields:
      FALLBACK_AGENT_SCHEMAS[row.agent_key]?.fields
        .filter((f) => !f.required)
        .map((f) => ({
          key: f.key,
          label: f.label,
          required: false,
          description: f.help_text || `${f.label} (${f.field_type})`,
        })) ??
      ref?.optionalStudentFields ??
      [],
    summarySupported: Boolean(meta.summary_schema || ref?.summarySupported),
    summarySchema: (meta.summary_schema as string | null) ?? null,
    dependencies: ref?.dependencies ?? [],
  };
}

function mapBackendProvider(row: BackendProvider): ProviderProfile {
  return {
    id: row.id,
    category: row.provider_type,
    providerKey: row.provider_name,
    providerName: row.provider_name.toUpperCase(),
    profileName: row.name,
    maskedApiKey: row.masked_credential || "Not configured",
    model: row.model_name,
    voice: row.voice_name || "",
    language: String(row.configuration?.language || "auto"),
    status: row.is_active ? "active" : "inactive",
    isDefault: row.is_default,
    endpointUrl: String(row.configuration?.endpoint_url || ""),
    extraSettings: row.configuration || {},
    lastTestedAt: null,
    lastTestResult: null,
  };
}

function mapBackendStudent(s: BackendStudent): Student {
  const profiles = s.agent_profiles || {};
  const firstProfileKey = Object.keys(profiles)[0] || "pre_admission";
  const firstProfileData = profiles[firstProfileKey]?.profile_data || {};
  return {
    id: s.id,
    studentName: s.student_name,
    phoneNumber: s.phone_number_masked,
    email: s.email || "",
    course:
      s.course ||
      String(firstProfileData.program_name || firstProfileData.course_name || ""),
    university:
      s.university ||
      String(firstProfileData.university_name || firstProfileData.preferred_university || ""),
    qualification: s.qualification || String(firstProfileData.qualification || ""),
    specialization: String(
      firstProfileData.specialization ||
        s.additional_data?.specialization ||
        s.additional_data?.diploma_specialization ||
        ""
    ),
    campaignId: null,
    campaignName: "Database Registry",
    agentId: firstProfileKey,
    callStatus: "pending",
    lastCallDate: null,
    additionalData: s.additional_data || {},
    agentProfiles: profiles,
  };
}

export const backendApi = {
  async checkHealth(): Promise<BackendHealth> {
    return apiRequest<BackendHealth>("/api/v1/health", { timeoutMs: 4000 });
  },

  async getAgents(): Promise<{ agents: Agent[]; uuidByKey: Record<string, string> }> {
    const res = await apiRequest<BackendPaginated<BackendAgent>>(
      "/api/v1/agents?page=1&page_size=50"
    );
    const uuidByKey: Record<string, string> = {};
    const agents = res.items.map((item) => {
      uuidByKey[item.agent_key] = item.id;
      return mapBackendAgent(item);
    });
    return { agents, uuidByKey };
  },

  async getAgentSchemas(): Promise<Record<string, AgentStudentSchema>> {
    const list = await apiRequest<AgentStudentSchema[]>("/api/v1/agents/schemas");
    const map: Record<string, AgentStudentSchema> = {};
    for (const s of list) {
      map[s.agent_key] = s;
    }
    return map;
  },

  async getAgentSchema(agentRef: string): Promise<AgentStudentSchema> {
    return apiRequest<AgentStudentSchema>(
      `/api/v1/agents/${encodeURIComponent(agentRef)}/schema`
    );
  },

  async getProviderProfiles(): Promise<ProviderProfile[]> {
    const res = await apiRequest<BackendPaginated<BackendProvider>>(
      "/api/v1/providers?page=1&page_size=100"
    );
    return res.items.map(mapBackendProvider);
  },

  async createProviderProfile(payload: {
    name: string;
    provider_type: ProviderCategory;
    provider_name: string;
    model_name: string;
    voice_name: string | null;
    api_key?: string;
    is_default: boolean;
    is_active: boolean;
    configuration: Record<string, unknown>;
  }): Promise<ProviderProfile> {
    const created = await apiRequest<BackendProvider>("/api/v1/providers", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    return mapBackendProvider(created);
  },

  async updateProviderProfile(
    id: string,
    payload: Record<string, unknown>
  ): Promise<ProviderProfile> {
    const updated = await apiRequest<BackendProvider>(`/api/v1/providers/${id}`, {
      method: "PUT",
      body: JSON.stringify(payload),
    });
    return mapBackendProvider(updated);
  },

  async deleteProviderProfile(id: string): Promise<void> {
    await apiRequest<void>(`/api/v1/providers/${id}`, { method: "DELETE" });
  },

  async setDefaultProvider(id: string): Promise<ProviderProfile> {
    const updated = await apiRequest<BackendProvider>(
      `/api/v1/providers/${id}/set-default`,
      { method: "POST" }
    );
    return mapBackendProvider(updated);
  },

  async testProvider(id: string): Promise<{
    ok: boolean;
    latencyMs: number;
    message: string;
    checkedAt: string;
  }> {
    const res = await apiRequest<{
      ok: boolean;
      latency_ms: number;
      message: string;
      checked_at: string;
    }>(`/api/v1/providers/${id}/test`, { method: "POST" });
    return {
      ok: res.ok,
      latencyMs: res.latency_ms,
      message: res.message,
      checkedAt: res.checked_at,
    };
  },

  async getPrompts(): Promise<Prompt[]> {
    const res = await apiRequest<BackendPaginated<BackendPrompt>>(
      "/api/v1/prompts?page=1&page_size=100"
    );
    return Promise.all(
      res.items.map(async (p) => {
        const versions = await apiRequest<BackendPromptVersion[]>(
          `/api/v1/prompts/${p.id}/versions`
        );
        return {
          id: p.id,
          name: p.prompt_name,
          agentId: p.agent_key || p.agent_id,
          agentName: p.agent_name || p.agent_key || "Agent",
          category: (p.prompt_category as Prompt["category"]) || "System Prompt",
          version: `v${p.current_version}`,
          lastUpdated: p.updated_at,
          status: p.latest_status,
          content: p.latest_content,
          versions: versions.map((v) => ({
            version: `v${v.version_number}`,
            versionId: v.id,
            status: v.status,
            content: v.prompt_content,
            updatedAt: v.created_at,
            updatedBy: v.created_by,
            changeNote: v.change_note,
          })),
        } as Prompt;
      })
    );
  },

  async savePromptDraft(promptId: string, content: string, changeNote: string): Promise<void> {
    await apiRequest(`/api/v1/prompts/${promptId}`, {
      method: "PUT",
      body: JSON.stringify({
        prompt_content: content,
        change_note: changeNote || "Draft saved from UI",
        created_by: "operator",
      }),
    });
  },

  async publishPrompt(promptId: string, content: string, changeNote: string): Promise<void> {
    await apiRequest(`/api/v1/prompts/${promptId}/publish`, {
      method: "POST",
      body: JSON.stringify({
        prompt_content: content,
        change_note: changeNote || "Published from UI",
        created_by: "operator",
      }),
    });
  },

  async restorePromptVersion(promptId: string, versionId: string): Promise<void> {
    await apiRequest(`/api/v1/prompts/${promptId}/restore/${versionId}`, {
      method: "POST",
    });
  },

  async getStudents(): Promise<Student[]> {
    const res = await apiRequest<BackendPaginated<BackendStudent>>(
      "/api/v1/students?page=1&page_size=100"
    );
    return res.items.map(mapBackendStudent);
  },

  async createStudent(payload: {
    student_name: string;
    phone_number: string;
    email?: string;
    course?: string;
    university?: string;
    qualification?: string;
    additional_data?: Record<string, unknown>;
    agent_key?: string;
    agent_data?: Record<string, unknown>;
    strict_validation?: boolean;
  }): Promise<Student> {
    const created = await apiRequest<BackendStudent>("/api/v1/students", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    return mapBackendStudent(created);
  },

  async updateStudent(
    studentId: string,
    payload: {
      student_name?: string;
      phone_number?: string;
      email?: string | null;
      course?: string | null;
      university?: string | null;
      qualification?: string | null;
      agent_key?: string;
      agent_data?: Record<string, unknown>;
      strict_validation?: boolean;
    }
  ): Promise<Student> {
    const updated = await apiRequest<BackendStudent>(`/api/v1/students/${studentId}`, {
      method: "PUT",
      body: JSON.stringify(payload),
    });
    return mapBackendStudent(updated);
  },

  async upsertStudentAgentProfile(
    studentId: string,
    agentKey: string,
    profileData: Record<string, unknown>,
    strictRequired = false
  ): Promise<StudentAgentProfile> {
    return apiRequest<StudentAgentProfile>(
      `/api/v1/students/${studentId}/agent-profiles/${encodeURIComponent(agentKey)}`,
      {
        method: "PUT",
        body: JSON.stringify({
          profile_data: profileData,
          strict_required: strictRequired,
        }),
      }
    );
  },

  async previewStudentsFile(
    file: File,
    agentKey: string | null,
    columnMapping: Record<string, string>
  ): Promise<StudentImportPreviewResponse> {
    const form = new FormData();
    form.append("file", file);
    if (agentKey) form.append("agent_key", agentKey);
    form.append("column_mapping", JSON.stringify(columnMapping));
    return apiRequest<StudentImportPreviewResponse>("/api/v1/students/import/preview", {
      method: "POST",
      body: form,
      timeoutMs: 20000,
    });
  },

  async importStudentsFile(
    file: File,
    columnMapping: Record<string, string>,
    agentKey?: string | null,
    updateExistingProfiles = false
  ): Promise<BackendImportResponse> {
    const form = new FormData();
    form.append("file", file);
    form.append("column_mapping", JSON.stringify(columnMapping));
    if (agentKey) form.append("agent_key", agentKey);
    if (updateExistingProfiles) form.append("update_existing_profiles", "true");
    return apiRequest<BackendImportResponse>("/api/v1/students/import", {
      method: "POST",
      body: form,
      timeoutMs: 20000,
    });
  },

  async validateCampaignStudents(
    agentIdOrKey: string,
    studentIds: string[],
    isUuid = false
  ): Promise<CampaignStudentsValidateResponse> {
    return apiRequest<CampaignStudentsValidateResponse>(
      "/api/v1/campaigns/validate-students",
      {
        method: "POST",
        body: JSON.stringify(
          isUuid
            ? { agent_id: agentIdOrKey, student_ids: studentIds }
            : { agent_key: agentIdOrKey, student_ids: studentIds }
        ),
      }
    );
  },

  async getCampaigns(): Promise<Campaign[]> {
    const res = await apiRequest<BackendPaginated<BackendCampaign>>(
      "/api/v1/campaigns?page=1&page_size=50"
    );
    return res.items.map((c) => {
      const snap = c.snapshot;
      const prov = snap?.provider_configuration_snapshot;
      const prm = snap?.prompt_configuration_snapshot;
      return {
        id: c.id,
        name: c.campaign_name,
        description: c.description,
        agentId: snap?.campaign_settings_snapshot?.agent_key || c.agent_id,
        agentName: c.agent_name || "Agent",
        totalStudents: c.total_students,
        completedCalls: c.completed_calls,
        pendingCalls: c.pending_calls,
        failedCalls: c.failed_calls,
        status: c.status,
        scheduledTime: c.scheduled_at || c.created_at,
        createdAt: c.created_at,
        estimatedExpenditureInr: 0,
        configSnapshot: {
          capturedAt: snap?.created_at || c.created_at,
          agentId: snap?.campaign_settings_snapshot?.agent_key || c.agent_id,
          agentName: c.agent_name || "Agent",
          promptId: prm?.prompt_id || "",
          promptName: prm?.prompt_name || "Snapshot Prompt",
          promptVersion: prm?.version_number ? `v${prm.version_number}` : "custom",
          promptContent: prm?.prompt_content || "",
          llmProfileId: prov?.llm?.profile_id || "",
          llmProfileName: prov?.llm?.name || "LLM Profile",
          sttProfileId: prov?.stt?.profile_id || "",
          sttProfileName: prov?.stt?.name || "STT Profile",
          ttsProfileId: prov?.tts?.profile_id || "",
          ttsProfileName: prov?.tts?.name || "TTS Profile",
          telephonyProfileId: prov?.telephony?.profile_id || null,
          telephonyProfileName: prov?.telephony?.name || "Not Selected",
          studentFieldSchemaVersion:
            snap?.campaign_settings_snapshot?.student_field_schema_version,
          studentFieldSchemaSnapshot:
            snap?.campaign_settings_snapshot?.student_field_schema_snapshot,
        },
      };
    });
  },

  async createCampaign(payload: Record<string, unknown>): Promise<Campaign> {
    const created = await apiRequest<BackendCampaign>("/api/v1/campaigns", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    const list = await backendApi.getCampaigns();
    return list.find((c) => c.id === created.id) ?? list[0];
  },

  async transitionCampaign(
    id: string,
    action: "pause" | "resume" | "stop"
  ): Promise<void> {
    await apiRequest(`/api/v1/campaigns/${id}/${action}`, { method: "POST" });
  },

  async getCalls(): Promise<CallRecord[]> {
    const res = await apiRequest<BackendPaginated<BackendCall>>(
      "/api/v1/calls?page=1&page_size=50"
    );
    return res.items.map((c) => ({
      callId: c.id,
      studentName: c.student_name || "Unknown",
      maskedPhone: c.phone_masked || "—",
      agentId: c.agent_id,
      agentName: c.agent_name || "Agent",
      campaignId: c.campaign_id || "",
      campaignName: "Campaign",
      startTime: c.started_at || c.created_at,
      durationSeconds: c.duration_seconds,
      status: c.call_status,
      identityVerified: c.call_status === "completed_verified",
      estimatedCostInr: c.estimated_cost_inr,
      providerUsage: {
        llmProvider: "Backend Persisted",
        llmModel: "n/a",
        inputTokens: 0,
        outputTokens: 0,
        sttProvider: "n/a",
        sttSeconds: c.duration_seconds,
        ttsProvider: "n/a",
        ttsBilledChars: 0,
        telephonyProvider: "Pending Phase 5",
        telephonyBillableMinutes: 0,
        llmCostInr: 0,
        sttCostInr: 0,
        ttsCostInr: 0,
        telephonyCostInr: 0,
      },
      transcript: c.transcript.map((t, idx) => ({
        turn: t.turn ?? idx + 1,
        speaker: t.speaker ?? "sara",
        text: t.text ?? "",
        timestamp: t.timestamp ?? "00:00",
        stage: t.stage,
      })),
      summary: {
        overview: c.summary?.overview || "No summary recorded.",
        outcome: c.summary?.outcome || c.call_status,
        followUpRequired: Boolean(c.summary?.followUpRequired),
        followUpDetails: c.summary?.followUpDetails ?? null,
        keyPoints: c.summary?.keyPoints ?? [],
      },
    }));
  },

  async getBillingData(): Promise<{
    summary: BillingSummary;
    usage: UsageRecord[];
  }> {
    const [sum, usageRes, provRes] = await Promise.all([
      apiRequest<BackendBillingSummary>("/api/v1/billing/summary"),
      apiRequest<BackendPaginated<BackendUsageItem>>("/api/v1/billing/usage"),
      apiRequest<BackendProviderBalance[]>("/api/v1/billing/providers"),
    ]);

    return {
      summary: {
        isSimulated: true,
        currency: "INR",
        unpricedUsageCount: sum.unpriced_usage_count ?? 0,
        unpricedByServiceType: sum.unpriced_by_service_type ?? {},
        remainingBudgetIsReliable: sum.remaining_budget_is_reliable ?? (sum.unpriced_usage_count ?? 0) === 0,
        budgetReliabilityNote: sum.budget_reliability_note ?? null,
        budget: {
          allocatedBudgetInr: sum.allocated_budget_inr,
          estimatedSpentInr: sum.estimated_expenditure_inr,
          invoicedSpentInr: sum.invoiced_expenditure_inr,
          remainingBudgetInr: sum.remaining_allocated_budget_inr,
          utilizationPercent: sum.utilization_percent,
        },
        estimatedBreakdown: {
          llmCostInr: sum.by_service_type_inr.llm ?? 0,
          sttCostInr: sum.by_service_type_inr.stt ?? 0,
          ttsCostInr: sum.by_service_type_inr.tts ?? 0,
          telephonyCostInr: sum.by_service_type_inr.telephony ?? 0,
          totalEstimatedCostInr: sum.estimated_expenditure_inr,
        },
        efficiencyMetrics: {
          costPerCallInr: 0,
          costPerMinuteInr: 0,
          totalBillableMinutes: 0,
          totalSimulatedCalls: 0,
        },
        dailySeries: [],
        providerBalances: provRes.map((p) => ({
          providerKey: p.provider_profile_id,
          providerName: p.provider_name,
          category: p.provider_type,
          connectionStatus: "not_connected",
          walletBalanceInr: p.actual_wallet_balance_inr,
          unpricedUsageCount: p.unpriced_usage_count ?? 0,
          note: p.wallet_note,
        })),
      },
      usage: usageRes.items.map((u) => {
        const costStatus =
          u.cost_status ?? (u.estimated_cost_inr === null || u.estimated_cost_inr === undefined ? "unknown" : "calculated");
        return {
          id: u.id,
          providerKey: u.provider_profile_id || "",
          providerName: u.provider_name || u.service_type.toUpperCase(),
          serviceType: u.service_type.toUpperCase() as UsageRecord["serviceType"],
          modelOrVoice: u.model_name || "Configured Profile",
          usageQuantity: u.usage_quantity,
          usageUnit: u.usage_unit,
          costStatus,
          estimatedCostInr: costStatus === "unknown" ? null : u.estimated_cost_inr,
          usagePeriod: "Recorded Usage",
          date: u.usage_timestamp.slice(0, 10),
        };
      }),
    };
  },

  async getSettings(): Promise<PlatformSettings> {
    const res = await apiRequest<Record<string, unknown>>("/api/v1/settings");
    return {
      platformName: String(res.platform_name || "College Vidya AI Voice Calling Platform"),
      organization: String(res.organization || "College Vidya"),
      demoMode: true,
      defaultLlmProfileId: String(res.default_llm_profile_id || ""),
      defaultSttProfileId: String(res.default_stt_profile_id || ""),
      defaultTtsProfileId: String(res.default_tts_profile_id || ""),
      defaultTelephonyProfileId: String(res.default_telephony_profile_id || ""),
      defaultLanguage: String(res.default_language || "auto"),
      defaultTimezone: String(res.default_timezone || "Asia/Kolkata"),
      defaultMaxAttempts: Number(res.default_max_attempts ?? 3),
      defaultRetryIntervalMinutes: Number(res.default_retry_interval_minutes ?? 60),
      callingWindowStart: String(res.calling_window_start || "09:30"),
      callingWindowEnd: String(res.calling_window_end || "20:00"),
      concurrencyStatus: "not_configured",
      concurrencyPlaceholderLimit: null,
      concurrencyNote:
        "Pending Phase 4/5 backend worker pool & telephony integration.",
    };
  },

  async updateSettings(patch: Partial<PlatformSettings>): Promise<void> {
    await apiRequest("/api/v1/settings", {
      method: "PUT",
      body: JSON.stringify({
        organization: patch.organization || "College Vidya",
        platform_name: patch.platformName || "College Vidya AI Voice Calling Platform",
        default_llm_profile_id: patch.defaultLlmProfileId || null,
        default_stt_profile_id: patch.defaultSttProfileId || null,
        default_tts_profile_id: patch.defaultTtsProfileId || null,
        default_telephony_profile_id: patch.defaultTelephonyProfileId || null,
        default_language: patch.defaultLanguage || "auto",
        default_timezone: patch.defaultTimezone || "Asia/Kolkata",
        default_max_attempts: patch.defaultMaxAttempts ?? 3,
        default_retry_interval_minutes: patch.defaultRetryIntervalMinutes ?? 60,
        calling_window_start: patch.callingWindowStart || "09:30",
        calling_window_end: patch.callingWindowEnd || "20:00",
        concurrency_status: "not_configured",
      }),
    });
  },

  async createPlaygroundSession(
    payload: PlaygroundSessionCreatePayload
  ): Promise<PlaygroundSessionResponse> {
    return apiRequest<PlaygroundSessionResponse>("/api/v1/playground/sessions", {
      method: "POST",
      timeoutMs: 15000,
      body: JSON.stringify(payload),
    });
  },

  async deletePlaygroundSession(sessionId: string): Promise<void> {
    await apiRequest(`/api/v1/playground/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
      timeoutMs: 5000,
    });
  },
};

export const platformService = {
  async getAgents(options?: { includeNonProduction?: boolean }): Promise<Agent[]> {
    const list = INITIAL_AGENTS.filter((a) => options?.includeNonProduction || a.isProduction);
    return clone(list);
  },
  async getCampaigns(): Promise<Campaign[]> {
    return clone(INITIAL_CAMPAIGNS);
  },
  async getStudents(): Promise<Student[]> {
    return clone(INITIAL_STUDENTS);
  },
  async getProviders(): Promise<Provider[]> {
    return clone(PROVIDER_CATALOG);
  },
  async getProviderProfiles(): Promise<ProviderProfile[]> {
    return clone(INITIAL_PROVIDER_PROFILES);
  },
  async getPrompts(): Promise<Prompt[]> {
    return clone(INITIAL_PROMPTS);
  },
  async getCallHistory(): Promise<CallRecord[]> {
    return clone(INITIAL_CALL_HISTORY);
  },
  async getBillingSummary(preset: DateRangePreset = "30d"): Promise<BillingSummary> {
    const base = clone(INITIAL_BILLING_SUMMARY);
    const scaleMap: Record<DateRangePreset, number> = {
      today: 0.16,
      "7d": 0.48,
      "30d": 1,
      custom: 0.72,
    };
    const factor = scaleMap[preset];
    if (factor === 1) return base;
    base.estimatedBreakdown.totalEstimatedCostInr = Number(
      (base.estimatedBreakdown.totalEstimatedCostInr * factor).toFixed(2)
    );
    base.budget.estimatedSpentInr = base.estimatedBreakdown.totalEstimatedCostInr;
    return base;
  },
  async getUsageRecords(): Promise<UsageRecord[]> {
    return clone(INITIAL_USAGE_RECORDS);
  },
  async getPlatformSettings(): Promise<PlatformSettings> {
    return clone(INITIAL_PLATFORM_SETTINGS);
  },
  async simulateProviderConnectionTest(profile: ProviderProfile) {
    await new Promise((resolve) => setTimeout(resolve, 250));
    return {
      ok: profile.category !== "telephony",
      latencyMs: profile.category === "telephony" ? 0 : 145,
      message:
        profile.category === "telephony"
          ? "Simulated Demo Result: Telephony not integrated yet."
          : `Simulated Demo Check OK for ${profile.providerName}.`,
      checkedAt: new Date().toISOString(),
    };
  },
};

export function formatInr(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 2,
  }).format(value);
}

export function formatDuration(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}m ${secs.toString().padStart(2, "0")}s`;
}

export function formatIstTimestamp(iso: string | null): string {
  if (!iso) return "Not called yet";
  try {
    return new Intl.DateTimeFormat("en-IN", {
      dateStyle: "medium",
      timeStyle: "short",
    }).format(new Date(iso));
  } catch {
    return iso;
  }
}
