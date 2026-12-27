"use client";

import React, { useCallback, useMemo, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Eye,
  Lock,
  Pause,
  Play,
  Plus,
  Square,
  UserCheck,
  UserPlus,
  Wrench,
} from "lucide-react";
import { usePlatform } from "@/context/PlatformContext";
import {
  FALLBACK_AGENT_SCHEMAS,
  getStudentMissingFieldsForSchema,
  resolveStudentEffectiveValues,
} from "@/data/agentSchemas";
import { formatInr, formatIstTimestamp } from "@/services/platformService";
import { DynamicFieldRenderer } from "@/components/agents/DynamicFieldRenderer";
import {
  StatusBadge,
  formatStatusLabel,
  statusToVariant,
} from "@/components/ui/Badges";
import { Modal } from "@/components/ui/Modal";
import { SpreadsheetUploader } from "@/components/students/SpreadsheetUploaderModal";
import { isValidIndianPhone, normalizeIndianPhone } from "@/services/fileParser";
import type {
  AgentStudentSchema,
  Campaign,
  CampaignStudentValidationItem,
  Student,
} from "@/types/platform";

const STEPS = [
  "1. Campaign Info",
  "2. Student Selection & Check",
  "3. Provider Config",
  "4. Prompt Config",
  "5. Scheduling",
  "6. Review & Lock",
];

type WizardStudent = Omit<
  Student,
  "id" | "campaignId" | "campaignName" | "callStatus" | "lastCallDate"
>;

export default function CampaignsPage() {
  const {
    dataMode,
    agents,
    agentSchemas,
    campaigns,
    students,
    providerProfiles,
    prompts,
    createCampaign,
    updateCampaignStatus,
    validateCampaignStudents,
    saveStudentAgentProfile,
    uploadStudentSpreadsheet,
    notify,
    loading,
  } = usePlatform();

  const [viewingCampaign, setViewingCampaign] = useState<Campaign | null>(null);
  const [wizardOpen, setWizardOpen] = useState(false);
  const [step, setStep] = useState(0);
  const [submittingCampaign, setSubmittingCampaign] = useState(false);
  const [wizardError, setWizardError] = useState<string | null>(null);

  // Step 1
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [agentId, setAgentId] = useState("sara_post_admission");

  // Step 2: Existing DB roster + upload + dynamic manual student
  const [studentSourceMode, setStudentSourceMode] = useState<"existing" | "upload" | "manual">(
    "existing"
  );
  const [selectedStudentIds, setSelectedStudentIds] = useState<string[]>([]);
  const [validationMap, setValidationMap] = useState<
    Record<string, CampaignStudentValidationItem>
  >({});
  const [validatingRoster, setValidatingRoster] = useState(false);

  const [stagedStudents, setStagedStudents] = useState<WizardStudent[]>([]);
  const [manualValues, setManualValues] = useState<Record<string, unknown>>({});
  const [manualErrors, setManualErrors] = useState<Record<string, string>>({});
  const [manualBannerError, setManualBannerError] = useState<string | null>(null);

  // Inline missing-field remediation modal
  const [fixStudent, setFixStudent] = useState<Student | null>(null);
  const [fixValues, setFixValues] = useState<Record<string, unknown>>({});
  const [fixMissingKeys, setFixMissingKeys] = useState<string[]>([]);
  const [fixErrors, setFixErrors] = useState<Record<string, string>>({});
  const [savingFix, setSavingFix] = useState(false);

  // Step 3
  const [llmProfileId, setLlmProfileId] = useState("");
  const [sttProfileId, setSttProfileId] = useState("");
  const [ttsProfileId, setTtsProfileId] = useState("");
  const [telephonyProfileId, setTelephonyProfileId] = useState("");

  // Step 4
  const [selectedPromptId, setSelectedPromptId] = useState("");
  const [customPromptMode, setCustomPromptMode] = useState(false);
  const [customPromptText, setCustomPromptText] = useState("");

  // Step 5
  const [scheduleType, setScheduleType] = useState<"now" | "later">("later");
  const [scheduledDateTime, setScheduledDateTime] = useState("2026-12-27T11:00");

  const activeSchema: AgentStudentSchema =
    agentSchemas[agentId] ||
    FALLBACK_AGENT_SCHEMAS[agentId] ||
    FALLBACK_AGENT_SCHEMAS.sara_post_admission;

  const existingPhones = useMemo(
    () => new Set(students.map((s) => normalizeIndianPhone(s.phoneNumber).slice(-10))),
    [students]
  );

  const selectedAgent = agents.find((a) => a.id === agentId) ?? agents[0];
  const agentPrompts = prompts.filter((p) => p.agentId === agentId);
  const selectedPrompt =
    prompts.find((p) => p.id === selectedPromptId) ?? agentPrompts[0] ?? prompts[0];

  const runServerRosterValidation = useCallback(
    async (targetAgent: string, ids: string[]) => {
      if (ids.length === 0) {
        setValidationMap({});
        return;
      }
      setValidatingRoster(true);
      try {
        const res = await validateCampaignStudents(targetAgent, ids);
        const map: Record<string, CampaignStudentValidationItem> = {};
        for (const item of res.results) {
          map[item.student_id] = item;
        }
        setValidationMap(map);
      } catch (err) {
        notify({
          tone: "error",
          title: "Eligibility check failed",
          message: err instanceof Error ? err.message : "Could not validate students",
        });
      } finally {
        setValidatingRoster(false);
      }
    },
    [notify, validateCampaignStudents]
  );

  const initManualFormDefaults = (schema: AgentStudentSchema) => {
    const init: Record<string, unknown> = {};
    for (const f of schema.fields) {
      init[f.key] = f.default_value ?? (f.nullable ? null : "");
    }
    setManualValues(init);
    setManualErrors({});
    setManualBannerError(null);
  };

  const resetWizard = () => {
    const initialAgentId = agents[0]?.id ?? "sara_post_admission";
    const matchingPrompt = prompts.find((p) => p.agentId === initialAgentId) ?? prompts[0];
    const initialSchema =
      agentSchemas[initialAgentId] || FALLBACK_AGENT_SCHEMAS[initialAgentId];
    setStep(0);
    setName("");
    setDescription("");
    setAgentId(initialAgentId);
    setStudentSourceMode("existing");
    setSelectedStudentIds([]);
    setValidationMap({});
    setStagedStudents([]);
    setWizardError(null);
    if (initialSchema) initManualFormDefaults(initialSchema);
    setLlmProfileId(
      providerProfiles.find((p) => p.category === "llm" && p.isDefault)?.id ??
        providerProfiles.find((p) => p.category === "llm")?.id ??
        ""
    );
    setSttProfileId(
      providerProfiles.find((p) => p.category === "stt" && p.isDefault)?.id ??
        providerProfiles.find((p) => p.category === "stt")?.id ??
        ""
    );
    setTtsProfileId(
      providerProfiles.find((p) => p.category === "tts" && p.isDefault)?.id ??
        providerProfiles.find((p) => p.category === "tts")?.id ??
        ""
    );
    setTelephonyProfileId(
      providerProfiles.find((p) => p.category === "telephony")?.id ?? ""
    );
    setSelectedPromptId(matchingPrompt?.id ?? "");
    setCustomPromptMode(false);
    setCustomPromptText(matchingPrompt?.content ?? "");
    setScheduleType("later");
    setWizardOpen(true);
  };

  const handleAgentChange = (nextAgentId: string) => {
    setAgentId(nextAgentId);
    const matchingPrompt = prompts.find((p) => p.agentId === nextAgentId);
    if (matchingPrompt) {
      setSelectedPromptId(matchingPrompt.id);
      setCustomPromptText(matchingPrompt.content);
    }
    const nextSchema =
      agentSchemas[nextAgentId] || FALLBACK_AGENT_SCHEMAS[nextAgentId];
    if (nextSchema) initManualFormDefaults(nextSchema);
    setStagedStudents([]);
    void runServerRosterValidation(nextAgentId, selectedStudentIds);
  };

  const toggleStudentSelection = (studentId: string) => {
    const nextIds = selectedStudentIds.includes(studentId)
      ? selectedStudentIds.filter((id) => id !== studentId)
      : [...selectedStudentIds, studentId];
    setSelectedStudentIds(nextIds);
    void runServerRosterValidation(agentId, nextIds);
  };

  const openFixModal = (stu: Student, missingKeys: string[]) => {
    const effective = resolveStudentEffectiveValues(stu, agentId);
    const initial: Record<string, unknown> = {};
    for (const f of activeSchema.fields) {
      initial[f.key] =
        effective[f.key] !== undefined
          ? effective[f.key]
          : (f.default_value ?? (f.nullable ? null : ""));
    }
    setFixStudent(stu);
    setFixValues(initial);
    setFixMissingKeys(missingKeys);
    setFixErrors({});
  };

  const handleSaveFixStudent = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!fixStudent) return;
    const errs: Record<string, string> = {};
    for (const f of activeSchema.fields) {
      if (f.required) {
        const val = fixValues[f.key];
        if (val === null || val === undefined || String(val).trim() === "") {
          errs[f.key] = `${f.label} is required.`;
        }
      }
    }
    setFixErrors(errs);
    if (Object.keys(errs).length > 0) return;

    setSavingFix(true);
    try {
      const payload = { ...fixValues };
      delete payload.student_name;
      delete payload.phone_number;
      await saveStudentAgentProfile(fixStudent.id, agentId, payload, true);
      setFixStudent(null);
      await runServerRosterValidation(agentId, selectedStudentIds);
    } finally {
      setSavingFix(false);
    }
  };

  const handleAddManualStudent = () => {
    setManualBannerError(null);
    const errs: Record<string, string> = {};
    for (const f of activeSchema.fields) {
      const v = manualValues[f.key];
      const str = v === null || v === undefined ? "" : String(v).trim();
      if (f.required && !str) {
        errs[f.key] = `${f.label} is required for ${activeSchema.display_name}.`;
      } else if (f.key === "phone_number" && str && !isValidIndianPhone(str)) {
        errs[f.key] = "Enter a valid Indian phone number (+91-9XXXXXXXXX).";
      }
    }
    setManualErrors(errs);
    if (Object.keys(errs).length > 0) {
      setManualBannerError("Fill all highlighted required fields before adding.");
      return;
    }

    const nameVal = String(manualValues.student_name || "").trim();
    const phoneVal = String(manualValues.phone_number || "").trim();
    const courseVal = String(
      manualValues.program_name || manualValues.course_name || ""
    ).trim();
    const uniVal = String(
      manualValues.university_name || manualValues.preferred_university || ""
    ).trim();

    setStagedStudents((prev) => [
      ...prev,
      {
        studentName: nameVal,
        phoneNumber: phoneVal,
        email: String(manualValues.email || "").trim(),
        course: courseVal || "Online Program",
        university: uniVal || "Unassigned",
        qualification: String(manualValues.qualification || "Unspecified"),
        specialization: String(manualValues.specialization || ""),
        agentId,
        additionalData: {},
        agentProfiles: {
          [agentId]: {
            student_id: "staged",
            agent_key: agentId,
            schema_version: activeSchema.schema_version,
            profile_data: { ...manualValues },
            is_complete: true,
            missing_required_fields: [],
          },
        },
      },
    ]);
    initManualFormDefaults(activeSchema);
  };

  const invalidSelectedStudents = useMemo(() => {
    return selectedStudentIds
      .map((sid) => {
        const stu = students.find((s) => s.id === sid);
        const srv = validationMap[sid];
        if (!stu) return null;
        if (srv) {
          return srv.valid
            ? null
            : {
                student: stu,
                missingKeys: srv.missing_required_fields,
                missingLabels: srv.missing_field_labels,
              };
        }
        const localMissing = getStudentMissingFieldsForSchema(stu, activeSchema);
        if (localMissing.length === 0) return null;
        return {
          student: stu,
          missingKeys: localMissing,
          missingLabels: localMissing.map(
            (k) => activeSchema.fields.find((f) => f.key === k)?.label || k
          ),
        };
      })
      .filter((x): x is NonNullable<typeof x> => Boolean(x));
  }, [selectedStudentIds, students, validationMap, activeSchema]);

  const llmProfiles = providerProfiles.filter((p) => p.category === "llm");
  const sttProfiles = providerProfiles.filter((p) => p.category === "stt");
  const ttsProfiles = providerProfiles.filter((p) => p.category === "tts");
  const telProfiles = providerProfiles.filter((p) => p.category === "telephony");

  const effectiveStudentCount = selectedStudentIds.length + stagedStudents.length;
  const estimatedCostInr = Number(((effectiveStudentCount || 1) * 5.8).toFixed(2));

  const canProceedStep = () => {
    if (step === 0) return name.trim().length >= 3 && Boolean(agentId);
    if (step === 1) {
      return (
        effectiveStudentCount > 0 &&
        invalidSelectedStudents.length === 0 &&
        !validatingRoster
      );
    }
    return true;
  };

  const handleFinalizeCampaign = async () => {
    setWizardError(null);
    const llmProf = providerProfiles.find((p) => p.id === llmProfileId);
    const sttProf = providerProfiles.find((p) => p.id === sttProfileId);
    const ttsProf = providerProfiles.find((p) => p.id === ttsProfileId);
    const telProf = providerProfiles.find((p) => p.id === telephonyProfileId);

    setSubmittingCampaign(true);
    try {
      await createCampaign({
        name: name.trim(),
        description: description.trim() || "Agent-validated outbound calling campaign",
        agentId,
        studentIds: selectedStudentIds,
        totalStudents: effectiveStudentCount,
        scheduledTime:
          scheduleType === "now"
            ? new Date().toISOString()
            : `${scheduledDateTime}:00+05:30`,
        estimatedExpenditureInr: estimatedCostInr,
        configSnapshot: {
          capturedAt: new Date().toISOString(),
          agentId,
          agentName: selectedAgent?.displayName ?? agentId,
          promptId: selectedPrompt?.id ?? "",
          promptName: customPromptMode
            ? `${selectedPrompt?.name ?? "Prompt"} (Campaign Custom)`
            : selectedPrompt?.name ?? "Default Prompt",
          promptVersion: customPromptMode
            ? "campaign-override"
            : selectedPrompt?.version ?? "v1.0",
          promptContent: customPromptMode
            ? customPromptText
            : selectedPrompt?.content ?? "",
          llmProfileId,
          llmProfileName: llmProf?.profileName ?? "Default LLM",
          sttProfileId,
          sttProfileName: sttProf?.profileName ?? "Default STT",
          ttsProfileId,
          ttsProfileName: ttsProf?.profileName ?? "Default TTS",
          telephonyProfileId: telephonyProfileId || null,
          telephonyProfileName: telProf?.profileName ?? "Unconfigured",
          studentFieldSchemaVersion: activeSchema.schema_version,
          studentFieldSchemaSnapshot: activeSchema,
        },
        newStudents: stagedStudents,
      });
      setWizardOpen(false);
    } catch (err) {
      setWizardError(
        err instanceof Error ? err.message : "Backend validation rejected campaign creation."
      );
    } finally {
      setSubmittingCampaign(false);
    }
  };

  if (loading) {
    return (
      <div className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900" />
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div>
          <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
            Outbound Calling Campaigns ({campaigns.length})
          </h2>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Authoritative validation ensures every student satisfies the selected agent&apos;s required fields and locks the schema snapshot at launch.
          </p>
        </div>
        <button
          type="button"
          onClick={resetWizard}
          className="inline-flex items-center gap-2 rounded-lg bg-[#1764B1] px-4 py-2.5 text-xs font-semibold text-white hover:bg-[#124B87] dark:bg-sky-600 dark:hover:bg-sky-500"
        >
          <Plus className="h-4 w-4" />
          Create Campaign
        </button>
      </div>

      {/* Campaign List */}
      <div className="space-y-4">
        {campaigns.map((camp) => (
          <div
            key={camp.id}
            className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900"
          >
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                    {camp.name}
                  </h3>
                  <StatusBadge variant={statusToVariant(camp.status)}>
                    {formatStatusLabel(camp.status)}
                  </StatusBadge>
                  <StatusBadge variant="blue">
                    <Lock className="h-3 w-3" />
                    Snapshot {camp.configSnapshot.promptVersion}
                  </StatusBadge>
                </div>
                <p className="text-xs text-slate-600 dark:text-slate-300">
                  {camp.description}
                </p>
                <div className="pt-1 text-xs text-slate-500 dark:text-slate-400">
                  Agent:{" "}
                  <strong className="text-slate-800 dark:text-slate-200">
                    {camp.agentName}
                  </strong>{" "}
                  • Scheduled:{" "}
                  <strong className="text-slate-800 dark:text-slate-200">
                    {formatIstTimestamp(camp.scheduledTime)}
                  </strong>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => setViewingCampaign(camp)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
                >
                  <Eye className="h-3.5 w-3.5" /> View Campaign
                </button>
                {camp.status === "running" && (
                  <button
                    type="button"
                    onClick={() => updateCampaignStatus(camp.id, "paused")}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-amber-300 bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-800 hover:bg-amber-100 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-300"
                  >
                    <Pause className="h-3.5 w-3.5" /> Pause
                  </button>
                )}
                {(camp.status === "paused" || camp.status === "scheduled") && (
                  <button
                    type="button"
                    onClick={() => updateCampaignStatus(camp.id, "running")}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-300 bg-emerald-50 px-3 py-1.5 text-xs font-medium text-emerald-800 hover:bg-emerald-100 dark:border-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-300"
                  >
                    <Play className="h-3.5 w-3.5" /> Resume
                  </button>
                )}
                {(camp.status === "running" ||
                  camp.status === "paused" ||
                  camp.status === "scheduled") && (
                  <button
                    type="button"
                    onClick={() => updateCampaignStatus(camp.id, "stopped")}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-100 dark:border-rose-800 dark:bg-rose-950/60 dark:text-rose-300"
                  >
                    <Square className="h-3.5 w-3.5" /> Stop
                  </button>
                )}
              </div>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3 rounded-xl bg-[#F1F5F9] p-3 text-xs dark:bg-slate-800/70 sm:grid-cols-5">
              <div>
                <div className="text-slate-500 dark:text-slate-400">Total Students</div>
                <div className="mt-0.5 text-sm font-bold text-slate-900 dark:text-slate-100">
                  {camp.totalStudents}
                </div>
              </div>
              <div>
                <div className="text-slate-500 dark:text-slate-400">Completed Calls</div>
                <div className="mt-0.5 text-sm font-bold text-emerald-700 dark:text-emerald-400">
                  {camp.completedCalls}
                </div>
              </div>
              <div>
                <div className="text-slate-500 dark:text-slate-400">Pending Calls</div>
                <div className="mt-0.5 text-sm font-bold text-amber-700 dark:text-amber-400">
                  {camp.pendingCalls}
                </div>
              </div>
              <div>
                <div className="text-slate-500 dark:text-slate-400">Failed Calls</div>
                <div className="mt-0.5 text-sm font-bold text-rose-700 dark:text-rose-400">
                  {camp.failedCalls}
                </div>
              </div>
              <div>
                <div className="text-slate-500 dark:text-slate-400">Estimated Cost</div>
                <div className="mt-0.5 text-sm font-bold text-[#1764B1] dark:text-sky-400">
                  {formatInr(camp.estimatedExpenditureInr)}
                </div>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* View Campaign Snapshot Modal */}
      <Modal
        open={Boolean(viewingCampaign)}
        onClose={() => setViewingCampaign(null)}
        title={viewingCampaign?.name ?? "Campaign Details"}
        subtitle="Immutable Campaign Configuration Snapshot"
        maxWidthClass="max-w-2xl"
      >
        {viewingCampaign && (
          <div className="space-y-4 text-xs">
            <div className="rounded-xl border border-blue-200 bg-blue-50 p-3 text-[#124B87] dark:border-sky-800 dark:bg-sky-950/40 dark:text-sky-200">
              Snapshot captured at{" "}
              <strong>{formatIstTimestamp(viewingCampaign.configSnapshot.capturedAt)}</strong>. Global edits to provider profiles, student schemas, or prompts will never modify this campaign.
            </div>
            <dl className="grid grid-cols-1 gap-3 rounded-xl border border-slate-200 p-4 dark:border-slate-800 sm:grid-cols-2">
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Selected Agent</dt>
                <dd className="font-semibold text-slate-900 dark:text-slate-100">
                  {viewingCampaign.configSnapshot.agentName}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Frozen Prompt Version</dt>
                <dd className="font-semibold text-slate-900 dark:text-slate-100">
                  {viewingCampaign.configSnapshot.promptName} (
                  {viewingCampaign.configSnapshot.promptVersion})
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">LLM Profile</dt>
                <dd className="font-semibold text-slate-900 dark:text-slate-100">
                  {viewingCampaign.configSnapshot.llmProfileName}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">STT Profile</dt>
                <dd className="font-semibold text-slate-900 dark:text-slate-100">
                  {viewingCampaign.configSnapshot.sttProfileName}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">TTS Profile</dt>
                <dd className="font-semibold text-slate-900 dark:text-slate-100">
                  {viewingCampaign.configSnapshot.ttsProfileName}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Telephony Profile</dt>
                <dd className="font-semibold text-slate-900 dark:text-slate-100">
                  {viewingCampaign.configSnapshot.telephonyProfileName}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Frozen Student Schema</dt>
                <dd className="font-semibold text-slate-900 dark:text-slate-100">
                  v
                  {viewingCampaign.configSnapshot.studentFieldSchemaVersion ||
                    viewingCampaign.configSnapshot.studentFieldSchemaSnapshot?.schema_version ||
                    "4e.1"}{" "}
                  (
                  {viewingCampaign.configSnapshot.studentFieldSchemaSnapshot?.required_fields
                    ?.length ?? 2}{" "}
                  required fields)
                </dd>
              </div>
            </dl>
            {viewingCampaign.configSnapshot.studentFieldSchemaSnapshot && (
              <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-800">
                <div className="mb-1.5 font-semibold text-slate-800 dark:text-slate-200">
                  Required Fields Locked Into Snapshot
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {viewingCampaign.configSnapshot.studentFieldSchemaSnapshot.fields
                    .filter((f) => f.required)
                    .map((f) => (
                      <span
                        key={f.key}
                        className="rounded-full bg-blue-50 px-2.5 py-0.5 text-[11px] font-medium text-[#1764B1] dark:bg-sky-950/60 dark:text-sky-300"
                      >
                        {f.label}
                      </span>
                    ))}
                </div>
              </div>
            )}
          </div>
        )}
      </Modal>

      {/* 6-Step Campaign Creation Wizard */}
      <Modal
        open={wizardOpen}
        onClose={() => setWizardOpen(false)}
        title="Create Campaign (Agent-Validated)"
        subtitle="Select an AI agent, validate student readiness against its required fields, and lock an immutable snapshot."
        maxWidthClass="max-w-4xl"
      >
        <div className="space-y-5 text-xs">
          {/* Stepper */}
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-6">
            {STEPS.map((label, idx) => (
              <button
                key={label}
                type="button"
                onClick={() => idx <= step && setStep(idx)}
                className={`rounded-lg border px-2 py-2 text-left text-[11px] font-medium ${
                  idx === step
                    ? "border-[#1764B1] bg-blue-50 text-[#1764B1] dark:border-sky-500 dark:bg-sky-950/60 dark:text-sky-300"
                    : idx < step
                      ? "border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300"
                      : "border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400"
                }`}
              >
                <span className="flex items-center gap-1">
                  {idx < step && <Check className="h-3 w-3 shrink-0" />}
                  {label}
                </span>
              </button>
            ))}
          </div>

          {/* Step 1: Campaign Information */}
          {step === 0 && (
            <div className="space-y-4">
              <label className="block">
                <span className="font-semibold text-slate-700 dark:text-slate-200">
                  Campaign Name *
                </span>
                <input
                  type="text"
                  required
                  placeholder="e.g., Post-Admission Welcome Batch — July 2026"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-slate-900 focus:border-[#1764B1] focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                />
              </label>
              <label className="block">
                <span className="font-semibold text-slate-700 dark:text-slate-200">
                  Description
                </span>
                <textarea
                  rows={2}
                  placeholder="Describe target audience or goal..."
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-slate-900 focus:border-[#1764B1] focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                />
              </label>
              <label className="block">
                <span className="font-semibold text-slate-700 dark:text-slate-200">
                  Select AI Agent *
                </span>
                <select
                  value={agentId}
                  onChange={(e) => handleAgentChange(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                >
                  {agents.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.displayName} ({a.id})
                    </option>
                  ))}
                </select>
              </label>

              <div className="rounded-xl border border-blue-200 bg-blue-50/70 p-3 dark:border-sky-800 dark:bg-sky-950/30">
                <div className="font-semibold text-[#124B87] dark:text-sky-200">
                  Required Student Fields for {activeSchema.display_name}
                </div>
                <p className="mt-0.5 text-[11px] text-slate-600 dark:text-slate-300">
                  {activeSchema.description}
                </p>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {activeSchema.fields
                    .filter((f) => f.required)
                    .map((f) => (
                      <span
                        key={f.key}
                        className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-semibold text-[#1764B1] shadow-2xs dark:bg-slate-900 dark:text-sky-300"
                      >
                        {f.label} *
                      </span>
                    ))}
                </div>
              </div>
            </div>
          )}

          {/* Step 2: Student Data & Validation */}
          {step === 1 && (
            <div className="space-y-4">
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => setStudentSourceMode("existing")}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium ${
                    studentSourceMode === "existing"
                      ? "bg-[#1764B1] text-white dark:bg-sky-600"
                      : "border border-slate-200 text-slate-700 dark:border-slate-700 dark:text-slate-200"
                  }`}
                >
                  <UserCheck className="h-3.5 w-3.5" />
                  Select Existing Students ({selectedStudentIds.length})
                </button>
                <button
                  type="button"
                  onClick={() => setStudentSourceMode("upload")}
                  className={`rounded-lg px-3 py-1.5 font-medium ${
                    studentSourceMode === "upload"
                      ? "bg-[#1764B1] text-white dark:bg-sky-600"
                      : "border border-slate-200 text-slate-700 dark:border-slate-700 dark:text-slate-200"
                  }`}
                >
                  Upload CSV / Excel
                </button>
                <button
                  type="button"
                  onClick={() => setStudentSourceMode("manual")}
                  className={`rounded-lg px-3 py-1.5 font-medium ${
                    studentSourceMode === "manual"
                      ? "bg-[#1764B1] text-white dark:bg-sky-600"
                      : "border border-slate-200 text-slate-700 dark:border-slate-700 dark:text-slate-200"
                  }`}
                >
                  Manual Entry ({stagedStudents.length} staged)
                </button>
              </div>

              {studentSourceMode === "existing" && (
                <div className="space-y-3">
                  {students.length === 0 ? (
                    <div className="rounded-xl border border-dashed border-slate-300 p-6 text-center text-slate-500 dark:border-slate-700 dark:text-slate-400">
                      No students in database yet. Switch to &quot;Upload CSV / Excel&quot; or &quot;Manual Entry&quot;.
                    </div>
                  ) : (
                    <div className="max-h-64 overflow-auto rounded-xl border border-slate-200 dark:border-slate-800">
                      <table className="min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
                        <thead className="sticky top-0 bg-slate-50 text-left font-semibold text-slate-600 dark:bg-slate-800 dark:text-slate-200">
                          <tr>
                            <th className="w-10 px-3 py-2">Pick</th>
                            <th className="px-3 py-2">Student</th>
                            <th className="px-3 py-2">Phone</th>
                            <th className="px-3 py-2">Readiness for {activeSchema.display_name}</th>
                            <th className="px-3 py-2 text-right">Fix</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                          {students.map((stu) => {
                            const checked = selectedStudentIds.includes(stu.id);
                            const srv = validationMap[stu.id];
                            const missingKeys = srv
                              ? srv.missing_required_fields
                              : getStudentMissingFieldsForSchema(stu, activeSchema);
                            const isValid = srv ? srv.valid : missingKeys.length === 0;
                            const missingLabels = srv
                              ? srv.missing_field_labels
                              : missingKeys.map(
                                  (k) =>
                                    activeSchema.fields.find((f) => f.key === k)?.label || k
                                );

                            return (
                              <tr
                                key={stu.id}
                                className={
                                  checked && !isValid
                                    ? "bg-amber-50/70 dark:bg-amber-950/30"
                                    : "hover:bg-slate-50 dark:hover:bg-slate-800/40"
                                }
                              >
                                <td className="px-3 py-2">
                                  <input
                                    type="checkbox"
                                    checked={checked}
                                    onChange={() => toggleStudentSelection(stu.id)}
                                    className="h-4 w-4 rounded border-slate-300"
                                  />
                                </td>
                                <td className="px-3 py-2 font-semibold text-slate-900 dark:text-slate-100">
                                  {stu.studentName}
                                </td>
                                <td className="px-3 py-2 font-mono text-slate-600 dark:text-slate-300">
                                  {stu.phoneNumber}
                                </td>
                                <td className="px-3 py-2">
                                  {isValid ? (
                                    <span className="inline-flex items-center gap-1 font-medium text-emerald-700 dark:text-emerald-400">
                                      <CheckCircle2 className="h-3.5 w-3.5" /> Ready
                                    </span>
                                  ) : (
                                    <span className="inline-flex items-center gap-1 font-medium text-amber-800 dark:text-amber-300">
                                      <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                                      Missing: {missingLabels.join(", ")}
                                    </span>
                                  )}
                                </td>
                                <td className="px-3 py-2 text-right">
                                  {!isValid && (
                                    <button
                                      type="button"
                                      onClick={() => openFixModal(stu, missingKeys)}
                                      className="inline-flex items-center gap-1 rounded-md border border-amber-300 bg-white px-2 py-1 text-[11px] font-semibold text-amber-800 hover:bg-amber-50 dark:border-amber-700 dark:bg-slate-900 dark:text-amber-300"
                                    >
                                      <Wrench className="h-3 w-3" /> Fill Missing Fields
                                    </button>
                                  )}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {invalidSelectedStudents.length > 0 && (
                    <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-rose-800 dark:border-rose-800 dark:bg-rose-950/40 dark:text-rose-200">
                      <strong>
                        Campaign Launch Blocked ({invalidSelectedStudents.length} incomplete student
                        record(s)):
                      </strong>{" "}
                      Click &quot;Fill Missing Fields&quot; above or uncheck incomplete leads before continuing.
                    </div>
                  )}
                </div>
              )}

              {studentSourceMode === "upload" && (
                <SpreadsheetUploader
                  existingPhones={existingPhones}
                  initialAgentKey={agentId}
                  lockAgentSelection
                  submitLabel="Validate & Attach to Campaign"
                  onConfirmRows={async (
                    rows,
                    _fileName,
                    rawFile,
                    columnMapping,
                    selectedAgentKey,
                    updateExisting
                  ) => {
                    if (dataMode === "backend" && rawFile && columnMapping) {
                      const res = await uploadStudentSpreadsheet(
                        rawFile,
                        columnMapping,
                        selectedAgentKey || agentId,
                        Boolean(updateExisting)
                      );
                      if (res.inserted_student_ids.length > 0) {
                        const mergedIds = Array.from(
                          new Set([...selectedStudentIds, ...res.inserted_student_ids])
                        );
                        setSelectedStudentIds(mergedIds);
                        setStudentSourceMode("existing");
                        await runServerRosterValidation(agentId, mergedIds);
                      }
                      return;
                    }
                    const converted: WizardStudent[] = rows.map((r) => ({
                      studentName: r.studentName,
                      phoneNumber: r.phoneNumber,
                      email: r.email,
                      course: r.course || "Online Program",
                      university: r.university || "Unassigned",
                      qualification: r.qualification || "Unspecified",
                      specialization: String(r.agentData?.specialization || ""),
                      agentId,
                      agentProfiles: {
                        [agentId]: {
                          student_id: "staged",
                          agent_key: agentId,
                          schema_version: activeSchema.schema_version,
                          profile_data: r.agentData || {},
                          is_complete: true,
                          missing_required_fields: [],
                        },
                      },
                    }));
                    setStagedStudents((prev) => [...prev, ...converted]);
                  }}
                />
              )}

              {studentSourceMode === "manual" && (
                <div className="space-y-3 rounded-xl border border-slate-200 p-4 dark:border-slate-800">
                  <DynamicFieldRenderer
                    schema={activeSchema}
                    values={manualValues}
                    onChange={(k, v) => {
                      setManualValues((prev) => ({ ...prev, [k]: v }));
                      if (manualErrors[k]) {
                        setManualErrors((prev) => {
                          const next = { ...prev };
                          delete next[k];
                          return next;
                        });
                      }
                    }}
                    fieldErrors={manualErrors}
                  />
                  {manualBannerError && (
                    <p className="font-medium text-rose-600 dark:text-rose-400">
                      {manualBannerError}
                    </p>
                  )}
                  <button
                    type="button"
                    onClick={handleAddManualStudent}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#1764B1] px-3 py-2 font-semibold text-white hover:bg-[#124B87] dark:bg-sky-600"
                  >
                    <UserPlus className="h-3.5 w-3.5" /> Add Validated Student to Campaign
                  </button>
                </div>
              )}

              {effectiveStudentCount > 0 && invalidSelectedStudents.length === 0 && (
                <div className="rounded-lg bg-emerald-50 p-3 font-medium text-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300">
                  {effectiveStudentCount} validated student(s) ready for{" "}
                  <strong>{activeSchema.display_name}</strong>.
                </div>
              )}
            </div>
          )}

          {/* Step 3: Provider Configuration */}
          {step === 2 && (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <label className="block">
                <span className="font-semibold text-slate-700 dark:text-slate-200">
                  LLM Profile
                </span>
                <select
                  value={llmProfileId}
                  onChange={(e) => setLlmProfileId(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                >
                  {llmProfiles.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.profileName}
                    </option>
                  ))}
                </select>
              </label>
              <label className="block">
                <span className="font-semibold text-slate-700 dark:text-slate-200">
                  STT Profile
                </span>
                <select
                  value={sttProfileId}
                  onChange={(e) => setSttProfileId(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                >
                  {sttProfiles.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.profileName}
                    </option>
                  ))}
                </select>
              </label>
              <label className="block">
                <span className="font-semibold text-slate-700 dark:text-slate-200">
                  TTS Profile
                </span>
                <select
                  value={ttsProfileId}
                  onChange={(e) => setTtsProfileId(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                >
                  {ttsProfiles.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.profileName}
                    </option>
                  ))}
                </select>
              </label>
              <label className="block">
                <span className="font-semibold text-slate-700 dark:text-slate-200">
                  Telephony Profile (Future Stage 5)
                </span>
                <select
                  value={telephonyProfileId}
                  onChange={(e) => setTelephonyProfileId(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                >
                  <option value="">Not Assigned</option>
                  {telProfiles.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.profileName}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          )}

          {/* Step 4: Prompt Configuration */}
          {step === 3 && (
            <div className="space-y-4">
              <label className="block">
                <span className="font-semibold text-slate-700 dark:text-slate-200">
                  Select Saved Prompt Version
                </span>
                <select
                  value={selectedPromptId}
                  onChange={(e) => {
                    const p = prompts.find((item) => item.id === e.target.value);
                    setSelectedPromptId(e.target.value);
                    if (p) setCustomPromptText(p.content);
                  }}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                >
                  {(agentPrompts.length > 0 ? agentPrompts : prompts).map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name} ({p.version} — {p.status})
                    </option>
                  ))}
                </select>
              </label>

              <label className="flex items-center gap-2 font-medium text-slate-700 dark:text-slate-200">
                <input
                  type="checkbox"
                  checked={customPromptMode}
                  onChange={(e) => {
                    setCustomPromptMode(e.target.checked);
                    if (e.target.checked && !customPromptText && selectedPrompt) {
                      setCustomPromptText(selectedPrompt.content);
                    }
                  }}
                />
                Use a campaign-specific edited prompt override (does not alter global prompt)
              </label>

              <textarea
                rows={7}
                readOnly={!customPromptMode}
                value={customPromptMode ? customPromptText : selectedPrompt?.content ?? ""}
                onChange={(e) => setCustomPromptText(e.target.value)}
                className={`w-full rounded-lg border border-slate-200 p-3 font-mono text-[11px] dark:border-slate-700 ${
                  customPromptMode
                    ? "bg-white text-slate-900 dark:bg-slate-900 dark:text-slate-100"
                    : "bg-slate-50 text-slate-600 dark:bg-slate-950 dark:text-slate-400"
                }`}
              />
            </div>
          )}

          {/* Step 5: Scheduling */}
          {step === 4 && (
            <div className="space-y-4">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <label className="flex cursor-pointer items-start gap-2 rounded-xl border border-slate-200 p-4 dark:border-slate-700">
                  <input
                    type="radio"
                    name="sched"
                    checked={scheduleType === "now"}
                    onChange={() => setScheduleType("now")}
                    className="mt-0.5"
                  />
                  <div>
                    <div className="font-semibold text-slate-900 dark:text-slate-100">
                      Queue Immediately
                    </div>
                    <div className="text-slate-500 dark:text-slate-400">
                      Marks campaign ready with frozen configuration &amp; schema snapshot.
                    </div>
                  </div>
                </label>
                <label className="flex cursor-pointer items-start gap-2 rounded-xl border border-slate-200 p-4 dark:border-slate-700">
                  <input
                    type="radio"
                    name="sched"
                    checked={scheduleType === "later"}
                    onChange={() => setScheduleType("later")}
                    className="mt-0.5"
                  />
                  <div>
                    <div className="font-semibold text-slate-900 dark:text-slate-100">
                      Schedule for Future Date &amp; Time
                    </div>
                    <div className="text-slate-500 dark:text-slate-400">
                      Recommended: Indian daytime window 09:30 AM - 08:00 PM IST.
                    </div>
                  </div>
                </label>
              </div>
              {scheduleType === "later" && (
                <label className="block max-w-xs">
                  <span className="font-semibold text-slate-700 dark:text-slate-200">
                    Scheduled Date &amp; Time (IST)
                  </span>
                  <input
                    type="datetime-local"
                    value={scheduledDateTime}
                    onChange={(e) => setScheduledDateTime(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                  />
                </label>
              )}
            </div>
          )}

          {/* Step 6: Review */}
          {step === 5 && (
            <div className="space-y-4">
              <div className="rounded-xl border border-blue-200 bg-blue-50 p-4 text-[#124B87] dark:border-sky-800 dark:bg-sky-950/40 dark:text-sky-200">
                <strong>Immutable Snapshot Guarantee:</strong> Saving this campaign freezes agent schema{" "}
                <code>{activeSchema.schema_version}</code>, prompt version, and provider profiles independently of future global edits.
              </div>
              <dl className="grid grid-cols-1 gap-3 rounded-xl border border-slate-200 p-4 dark:border-slate-800 sm:grid-cols-2">
                <div>
                  <dt className="text-slate-500 dark:text-slate-400">Campaign Name</dt>
                  <dd className="font-semibold text-slate-900 dark:text-slate-100">{name}</dd>
                </div>
                <div>
                  <dt className="text-slate-500 dark:text-slate-400">AI Agent</dt>
                  <dd className="font-semibold text-slate-900 dark:text-slate-100">
                    {selectedAgent?.displayName}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500 dark:text-slate-400">Validated Students</dt>
                  <dd className="font-semibold text-slate-900 dark:text-slate-100">
                    {effectiveStudentCount} student(s) passed{" "}
                    {activeSchema.required_fields.length} required field checks
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500 dark:text-slate-400">Estimated Cost</dt>
                  <dd className="font-semibold text-[#1764B1] dark:text-sky-400">
                    {formatInr(estimatedCostInr)}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500 dark:text-slate-400">Prompt Snapshot</dt>
                  <dd className="font-semibold text-slate-900 dark:text-slate-100">
                    {selectedPrompt?.name} (
                    {customPromptMode ? "Custom Edit" : selectedPrompt?.version})
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500 dark:text-slate-400">LLM / STT / TTS</dt>
                  <dd className="font-semibold text-slate-900 dark:text-slate-100">
                    {providerProfiles.find((p) => p.id === llmProfileId)?.providerName} /{" "}
                    {providerProfiles.find((p) => p.id === sttProfileId)?.providerName} /{" "}
                    {providerProfiles.find((p) => p.id === ttsProfileId)?.providerName}
                  </dd>
                </div>
              </dl>
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3 dark:border-emerald-800 dark:bg-emerald-950/30">
                <div className="flex items-center justify-between font-semibold text-emerald-800 dark:text-emerald-300">
                  <span>Pre-Launch Validation Report</span>
                  <span>
                    {effectiveStudentCount} / {effectiveStudentCount} Ready
                  </span>
                </div>
                <p className="mt-1 text-[11px] text-emerald-700 dark:text-emerald-400">
                  All selected and staged students passed{" "}
                  {activeSchema.fields
                    .filter((f) => f.required)
                    .map((f) => f.label)
                    .join(", ")}{" "}
                  checks for {activeSchema.display_name}.
                </p>
              </div>
              {wizardError && (
                <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 font-medium text-rose-700 dark:border-rose-800 dark:bg-rose-950/40 dark:text-rose-300">
                  {wizardError}
                </div>
              )}
            </div>
          )}

          {/* Footer Navigation */}
          <div className="flex items-center justify-between border-t border-slate-200 pt-4 dark:border-slate-800">
            <button
              type="button"
              disabled={step === 0}
              onClick={() => setStep((s) => Math.max(0, s - 1))}
              className="rounded-lg border border-slate-200 px-4 py-2 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:text-slate-200"
            >
              Back
            </button>
            {step < STEPS.length - 1 ? (
              <button
                type="button"
                disabled={!canProceedStep()}
                onClick={() => setStep((s) => Math.min(STEPS.length - 1, s + 1))}
                className="rounded-lg bg-[#1764B1] px-5 py-2 font-semibold text-white hover:bg-[#124B87] disabled:opacity-50 dark:bg-sky-600 dark:hover:bg-sky-500"
              >
                Continue
              </button>
            ) : (
              <button
                type="button"
                disabled={submittingCampaign || effectiveStudentCount === 0}
                onClick={() => void handleFinalizeCampaign()}
                className="rounded-lg bg-[#1764B1] px-5 py-2 font-semibold text-white hover:bg-[#124B87] disabled:opacity-50 dark:bg-sky-600 dark:hover:bg-sky-500"
              >
                {submittingCampaign ? "Creating Campaign..." : "Create Campaign"}
              </button>
            )}
          </div>
        </div>
      </Modal>

      {/* Inline Missing Field Remediation Modal */}
      <Modal
        open={Boolean(fixStudent)}
        onClose={() => setFixStudent(null)}
        title={`Complete Missing Fields — ${fixStudent?.studentName ?? ""}`}
        subtitle={`Updating ${activeSchema.display_name} profile fields only (other agent profiles remain untouched).`}
        maxWidthClass="max-w-2xl"
      >
        {fixStudent && (
          <form onSubmit={(e) => void handleSaveFixStudent(e)} className="space-y-4 text-xs">
            <DynamicFieldRenderer
              schema={activeSchema}
              values={fixValues}
              onChange={(k, v) => setFixValues((prev) => ({ ...prev, [k]: v }))}
              fieldErrors={fixErrors}
              highlightedKeys={fixMissingKeys}
            />
            <div className="flex justify-end gap-2 border-t border-slate-200 pt-3 dark:border-slate-800">
              <button
                type="button"
                onClick={() => setFixStudent(null)}
                className="rounded-lg border border-slate-200 px-4 py-2 text-slate-700 dark:border-slate-700 dark:text-slate-200"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={savingFix}
                className="rounded-lg bg-[#1764B1] px-4 py-2 font-semibold text-white hover:bg-[#124B87] disabled:opacity-50 dark:bg-sky-600"
              >
                {savingFix ? "Saving..." : "Save & Re-Validate"}
              </button>
            </div>
          </form>
        )}
      </Modal>
    </div>
  );
}
