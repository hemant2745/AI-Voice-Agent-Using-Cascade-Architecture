"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import {
  FALLBACK_AGENT_SCHEMAS,
  getStudentMissingFieldsForSchema,
} from "@/data/agentSchemas";
import { backendApi, platformService, type BackendImportResponse } from "@/services/platformService";
import {
  buildCreateProviderPayload,
  buildUpdateProviderPayload,
  maskCredentialPreview,
  sanitizeProviderErrorMessage,
} from "@/lib/providerCredentials";
import type {
  AddProviderProfileInput,
  Agent,
  AgentStudentSchema,
  BillingSummary,
  CallRecord,
  Campaign,
  CampaignConfigSnapshot,
  CampaignStatus,
  CampaignStudentsValidateResponse,
  DateRangePreset,
  PlatformSettings,
  Prompt,
  Provider,
  ProviderCategory,
  ProviderProfile,
  Student,
  StudentImportPreviewResponse,
  UpdateProviderProfilePatch,
  UsageRecord,
} from "@/types/platform";

export type DataSourceMode = "connecting" | "backend" | "error" | "demo";

export interface ToastNotice {
  id: string;
  tone: "success" | "info" | "warning" | "error";
  title: string;
  message?: string;
}

interface PlatformContextValue {
  loading: boolean;
  dataMode: DataSourceMode;
  backendError: string | null;
  retryBackendConnection: () => Promise<void>;
  activateDemoMode: () => Promise<void>;
  agents: Agent[];
  agentSchemas: Record<string, AgentStudentSchema>;
  campaigns: Campaign[];
  students: Student[];
  providers: Provider[];
  providerProfiles: ProviderProfile[];
  prompts: Prompt[];
  callHistory: CallRecord[];
  billingSummary: BillingSummary | null;
  usageRecords: UsageRecord[];
  settings: PlatformSettings | null;
  datePreset: DateRangePreset;
  setDatePreset: (preset: DateRangePreset) => void;
  toasts: ToastNotice[];
  notify: (notice: Omit<ToastNotice, "id">) => void;
  dismissToast: (id: string) => void;
  updateAgentConfig: (agentId: string, patch: Partial<Agent>) => void;
  createCampaign: (input: {
    name: string;
    description: string;
    agentId: string;
    totalStudents: number;
    scheduledTime: string;
    estimatedExpenditureInr: number;
    configSnapshot: CampaignConfigSnapshot;
    studentIds?: string[];
    newStudents?: Omit<Student, "id" | "campaignId" | "campaignName" | "callStatus" | "lastCallDate">[];
  }) => Promise<Campaign>;
  updateCampaignStatus: (campaignId: string, status: CampaignStatus) => void;
  addStudent: (
    student: Omit<Student, "id" | "callStatus" | "lastCallDate">,
    agentData?: Record<string, unknown>
  ) => Promise<Student | null>;
  saveStudentAgentProfile: (
    studentId: string,
    agentKey: string,
    profileData: Record<string, unknown>,
    strictRequired?: boolean
  ) => Promise<void>;
  validateCampaignStudents: (
    agentKey: string,
    studentIds: string[]
  ) => Promise<CampaignStudentsValidateResponse>;
  addStudentsBatch: (rows: Omit<Student, "id" | "callStatus" | "lastCallDate">[]) => number;
  previewStudentSpreadsheet: (
    file: File,
    agentKey: string | null,
    columnMapping: Record<string, string>
  ) => Promise<StudentImportPreviewResponse>;
  uploadStudentSpreadsheet: (
    file: File,
    columnMapping: Record<string, string>,
    agentKey?: string | null,
    updateExistingProfiles?: boolean
  ) => Promise<BackendImportResponse>;
  addProviderProfile: (profile: AddProviderProfileInput) => Promise<void>;
  updateProviderProfile: (id: string, patch: UpdateProviderProfilePatch) => Promise<void>;
  deleteProviderProfile: (id: string) => void;
  setDefaultProviderProfile: (category: ProviderCategory, id: string) => void;
  testProviderConnection: (id: string) => Promise<void>;
  savePromptDraft: (promptId: string, content: string, changeNote: string) => void;
  publishPromptVersion: (promptId: string, content: string, changeNote: string) => void;
  restorePromptVersion: (promptId: string, version: string) => void;
  updatePlatformSettings: (patch: Partial<PlatformSettings>) => void;
}

const PlatformContext = createContext<PlatformContextValue | null>(null);

export function PlatformProvider({ children }: { children: React.ReactNode }) {
  const [loading, setLoading] = useState(true);
  const [dataMode, setDataMode] = useState<DataSourceMode>("connecting");
  const [backendError, setBackendError] = useState<string | null>(null);
  const [agentUuidByKey, setAgentUuidByKey] = useState<Record<string, string>>({});

  const [agents, setAgents] = useState<Agent[]>([]);
  const [agentSchemas, setAgentSchemas] = useState<Record<string, AgentStudentSchema>>(
    FALLBACK_AGENT_SCHEMAS
  );
  const [campaigns, setCampaigns] = useState<Campaign[]>([]);
  const [students, setStudents] = useState<Student[]>([]);
  const [providers, setProviders] = useState<Provider[]>([]);
  const [providerProfiles, setProviderProfiles] = useState<ProviderProfile[]>([]);
  const [prompts, setPrompts] = useState<Prompt[]>([]);
  const [callHistory, setCallHistory] = useState<CallRecord[]>([]);
  const [billingSummary, setBillingSummary] = useState<BillingSummary | null>(null);
  const [usageRecords, setUsageRecords] = useState<UsageRecord[]>([]);
  const [settings, setSettings] = useState<PlatformSettings | null>(null);
  const [datePreset, setDatePresetState] = useState<DateRangePreset>("30d");
  const [toasts, setToasts] = useState<ToastNotice[]>([]);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const notify = useCallback(
    (notice: Omit<ToastNotice, "id">) => {
      const id = `toast_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
      setToasts((prev) => [...prev.slice(-3), { ...notice, id }]);
      setTimeout(() => {
        dismissToast(id);
      }, 4500);
    },
    [dismissToast]
  );

  const loadFromBackend = useCallback(async () => {
    setLoading(true);
    setBackendError(null);
    setDataMode("connecting");
    try {
      await backendApi.checkHealth();
      const [
        agentData,
        schemaMap,
        provCatalog,
        provProfiles,
        promptList,
        studentList,
        campaignList,
        callList,
        billingData,
        platSettings,
      ] = await Promise.all([
        backendApi.getAgents(),
        backendApi.getAgentSchemas().catch(() => FALLBACK_AGENT_SCHEMAS),
        platformService.getProviders(),
        backendApi.getProviderProfiles(),
        backendApi.getPrompts(),
        backendApi.getStudents(),
        backendApi.getCampaigns(),
        backendApi.getCalls(),
        backendApi.getBillingData(),
        backendApi.getSettings(),
      ]);

      setAgents(agentData.agents);
      setAgentUuidByKey(agentData.uuidByKey);
      setAgentSchemas({ ...FALLBACK_AGENT_SCHEMAS, ...schemaMap });
      setProviders(provCatalog);
      setProviderProfiles(provProfiles);
      setPrompts(promptList);
      setStudents(studentList);
      setCampaigns(campaignList);
      setCallHistory(callList);
      setBillingSummary(billingData.summary);
      setUsageRecords(billingData.usage);
      setSettings(platSettings);
      setDataMode("backend");
    } catch (err) {
      setDataMode("error");
      setBackendError(
        err instanceof Error
          ? err.message
          : "Unable to connect to FastAPI backend at configured URL."
      );
      setAgents([]);
      setCampaigns([]);
      setStudents([]);
      setProviderProfiles([]);
      setPrompts([]);
      setCallHistory([]);
      setUsageRecords([]);
    } finally {
      setLoading(false);
    }
  }, []);

  const activateDemoMode = useCallback(async () => {
    setLoading(true);
    setBackendError(null);
    const [
      ag,
      camp,
      stu,
      prov,
      prof,
      prm,
      calls,
      bill,
      usg,
      platSettings,
    ] = await Promise.all([
      platformService.getAgents({ includeNonProduction: false }),
      platformService.getCampaigns(),
      platformService.getStudents(),
      platformService.getProviders(),
      platformService.getProviderProfiles(),
      platformService.getPrompts(),
      platformService.getCallHistory(),
      platformService.getBillingSummary("30d"),
      platformService.getUsageRecords(),
      platformService.getPlatformSettings(),
    ]);
    setAgents(ag);
    setAgentSchemas(FALLBACK_AGENT_SCHEMAS);
    setCampaigns(camp);
    setStudents(stu);
    setProviders(prov);
    setProviderProfiles(prof);
    setPrompts(prm);
    setCallHistory(calls);
    setBillingSummary(bill);
    setUsageRecords(usg);
    setSettings(platSettings);
    setDataMode("demo");
    setLoading(false);
    notify({
      tone: "warning",
      title: "Demo Mode Activated",
      message: "Viewing simulated local mock data. Changes will not persist to PostgreSQL.",
    });
  }, [notify]);

  useEffect(() => {
    void loadFromBackend();
  }, [loadFromBackend]);

  const setDatePreset = useCallback(
    (preset: DateRangePreset) => {
      setDatePresetState(preset);
      if (dataMode === "demo") {
        void platformService.getBillingSummary(preset).then(setBillingSummary);
      }
    },
    [dataMode]
  );

  const updateAgentConfig = useCallback(
    (agentId: string, patch: Partial<Agent>) => {
      setAgents((prev) => prev.map((a) => (a.id === agentId ? { ...a, ...patch } : a)));
      notify({
        tone: "info",
        title: "Agent view updated",
        message: "Production JSON profiles remain preserved on disk.",
      });
    },
    [notify]
  );

  const createCampaign: PlatformContextValue["createCampaign"] = useCallback(
    async (input) => {
      if (dataMode === "backend") {
        const targetAgentUuid = agentUuidByKey[input.agentId] || input.agentId;
        const createdIds: string[] = [...(input.studentIds || [])];
        if (input.newStudents && input.newStudents.length > 0) {
          for (const ns of input.newStudents) {
            const created = await backendApi.createStudent({
              student_name: ns.studentName,
              phone_number: ns.phoneNumber,
              email: ns.email || undefined,
              course: ns.course || undefined,
              university: ns.university || undefined,
              qualification: ns.qualification || undefined,
              additional_data: ns.additionalData || {},
              agent_key: input.agentId,
              agent_data: ns.agentProfiles?.[input.agentId]?.profile_data || {},
              strict_validation: true,
            });
            createdIds.push(created.id);
          }
        }
        if (createdIds.length === 0) {
          throw new Error("Select or add at least one validated student before creating a campaign.");
        }
        const created = await backendApi.createCampaign({
          campaign_name: input.name,
          description: input.description,
          agent_id: targetAgentUuid,
          student_ids: createdIds,
          llm_profile_id: input.configSnapshot.llmProfileId,
          stt_profile_id: input.configSnapshot.sttProfileId,
          tts_profile_id: input.configSnapshot.ttsProfileId,
          telephony_profile_id: input.configSnapshot.telephonyProfileId,
          prompt_id: input.configSnapshot.promptId,
          prompt_override_content: input.configSnapshot.promptContent,
          scheduled_at: input.scheduledTime || null,
        });
        const [refreshedCampaigns, refreshedStudents] = await Promise.all([
          backendApi.getCampaigns(),
          backendApi.getStudents(),
        ]);
        setCampaigns(refreshedCampaigns);
        setStudents(refreshedStudents);
        notify({
          tone: "success",
          title: "Campaign saved to PostgreSQL",
          message: "Student schema snapshot & validated student roster locked cleanly.",
        });
        return created;
      }

      const id = `camp_local_${Date.now().toString().slice(-5)}`;
      const demoNewStudents: Student[] = (input.newStudents || []).map((ns, idx) => ({
        ...ns,
        id: `stu_camp_${Date.now()}_${idx}`,
        campaignId: id,
        campaignName: input.name,
        callStatus: "pending",
        lastCallDate: null,
      }));
      if (demoNewStudents.length > 0) {
        setStudents((prev) => [...demoNewStudents, ...prev]);
      }
      const fallbackCamp: Campaign = {
        id,
        name: input.name,
        description: input.description,
        agentId: input.agentId,
        agentName: input.configSnapshot.agentName,
        totalStudents: Math.max(input.totalStudents, (input.studentIds?.length || 0) + demoNewStudents.length),
        completedCalls: 0,
        pendingCalls: Math.max(input.totalStudents, (input.studentIds?.length || 0) + demoNewStudents.length),
        failedCalls: 0,
        status: "scheduled",
        scheduledTime: input.scheduledTime,
        createdAt: new Date().toISOString(),
        estimatedExpenditureInr: input.estimatedExpenditureInr,
        configSnapshot: {
          ...input.configSnapshot,
          studentFieldSchemaVersion: agentSchemas[input.agentId]?.schema_version || "4e.1",
          studentFieldSchemaSnapshot: agentSchemas[input.agentId],
        },
      };
      setCampaigns((prev) => [fallbackCamp, ...prev]);
      notify({
        tone: "success",
        title: "Demo campaign created",
        message: `"${input.name}" saved in demo state.`,
      });
      return fallbackCamp;
    },
    [agentSchemas, agentUuidByKey, dataMode, notify]
  );

  const updateCampaignStatus = useCallback(
    (campaignId: string, status: CampaignStatus) => {
      if (dataMode === "backend") {
        const action =
          status === "paused" ? "pause" : status === "stopped" ? "stop" : "resume";
        void backendApi
          .transitionCampaign(campaignId, action)
          .then(() => backendApi.getCampaigns().then(setCampaigns))
          .then(() =>
            notify({
              tone: "info",
              title: `Campaign updated (${action})`,
              message: "Persisted state transition in PostgreSQL.",
            })
          )
          .catch((err) =>
            notify({
              tone: "error",
              title: "State update failed",
              message: err instanceof Error ? err.message : "Backend error",
            })
          );
        return;
      }

      setCampaigns((prev) =>
        prev.map((c) => (c.id === campaignId ? { ...c, status } : c))
      );
      notify({ tone: "info", title: `Campaign marked ${status} (Demo)` });
    },
    [dataMode, notify]
  );

  const addStudent: PlatformContextValue["addStudent"] = useCallback(
    async (student, agentData) => {
      if (dataMode === "backend") {
        try {
          const created = await backendApi.createStudent({
            student_name: student.studentName,
            phone_number: student.phoneNumber,
            email: student.email || undefined,
            course: student.course || undefined,
            university: student.university || undefined,
            qualification: student.qualification || undefined,
            additional_data: student.additionalData || {},
            agent_key: student.agentId,
            agent_data: agentData || student.agentProfiles?.[student.agentId]?.profile_data || {},
            strict_validation: true,
          });
          const refreshed = await backendApi.getStudents();
          setStudents(refreshed);
          notify({ tone: "success", title: "Student saved to PostgreSQL" });
          return created;
        } catch (err) {
          const msg = err instanceof Error ? err.message : "Validation failed";
          notify({
            tone: "error",
            title: "Could not save student",
            message: msg,
          });
          throw err;
        }
      }

      const id = `stu_demo_${Date.now()}`;
      const profPayload = agentData || student.agentProfiles?.[student.agentId]?.profile_data || {};
      const demoStudent: Student = {
        ...student,
        id,
        callStatus: "pending",
        lastCallDate: null,
        agentProfiles: {
          ...(student.agentProfiles || {}),
          [student.agentId]: {
            student_id: id,
            agent_key: student.agentId,
            schema_version: agentSchemas[student.agentId]?.schema_version || "4e.1",
            profile_data: profPayload,
            is_complete: true,
            missing_required_fields: [],
          },
        },
      };
      setStudents((prev) => [demoStudent, ...prev]);
      notify({ tone: "success", title: "Student added (Demo)" });
      return demoStudent;
    },
    [agentSchemas, dataMode, notify]
  );

  const saveStudentAgentProfile: PlatformContextValue["saveStudentAgentProfile"] = useCallback(
    async (studentId, agentKey, profileData, strictRequired = true) => {
      if (dataMode === "backend") {
        await backendApi.upsertStudentAgentProfile(
          studentId,
          agentKey,
          profileData,
          strictRequired
        );
        const refreshed = await backendApi.getStudents();
        setStudents(refreshed);
        notify({ tone: "success", title: "Student agent profile updated" });
        return;
      }

      setStudents((prev) =>
        prev.map((s) => {
          if (s.id !== studentId) return s;
          const nextProfiles = {
            ...(s.agentProfiles || {}),
            [agentKey]: {
              student_id: studentId,
              agent_key: agentKey,
              schema_version: agentSchemas[agentKey]?.schema_version || "4e.1",
              profile_data: {
                ...(s.agentProfiles?.[agentKey]?.profile_data || {}),
                ...profileData,
              },
              is_complete: true,
              missing_required_fields: [],
            },
          };
          return {
            ...s,
            course:
              s.course ||
              String(profileData.program_name || profileData.course_name || ""),
            university:
              s.university ||
              String(profileData.university_name || profileData.preferred_university || ""),
            qualification: s.qualification || String(profileData.qualification || ""),
            agentProfiles: nextProfiles,
          };
        })
      );
      notify({ tone: "success", title: "Student agent profile updated (Demo)" });
    },
    [agentSchemas, dataMode, notify]
  );

  const validateCampaignStudents: PlatformContextValue["validateCampaignStudents"] = useCallback(
    async (agentKey, studentIds) => {
      if (dataMode === "backend" && studentIds.length > 0) {
        const uuid = agentUuidByKey[agentKey];
        return backendApi.validateCampaignStudents(
          uuid || agentKey,
          studentIds,
          Boolean(uuid)
        );
      }

      const schema = agentSchemas[agentKey];
      const results = studentIds
        .map((sid) => students.find((s) => s.id === sid))
        .filter((s): s is Student => Boolean(s))
        .map((stu) => {
          const missing = getStudentMissingFieldsForSchema(stu, schema);
          const labels = missing.map(
            (k) => schema?.fields.find((f) => f.key === k)?.label || k
          );
          return {
            student_id: stu.id,
            student_name: stu.studentName,
            phone_number_masked: stu.phoneNumber,
            valid: missing.length === 0,
            missing_required_fields: missing,
            missing_field_labels: labels,
            errors:
              labels.length > 0
                ? [`Missing required field(s): ${labels.join(", ")}`]
                : [],
            effective_data: {
              ...(stu.agentProfiles?.[agentKey]?.profile_data || {}),
              student_name: stu.studentName,
              phone_number: stu.phoneNumber,
            },
          };
        });
      const validCount = results.filter((r) => r.valid).length;
      return {
        agent_key: agentKey,
        schema_version: schema?.schema_version || "4e.1",
        all_valid: validCount === results.length,
        valid_count: validCount,
        invalid_count: results.length - validCount,
        results,
      };
    },
    [agentSchemas, agentUuidByKey, dataMode, students]
  );

  const addStudentsBatch: PlatformContextValue["addStudentsBatch"] = useCallback(
    (rows) => {
      setStudents((prev) => [
        ...rows.map((row, idx) => ({
          ...row,
          id: `stu_batch_${Date.now()}_${idx}`,
          callStatus: "pending" as const,
          lastCallDate: null,
        })),
        ...prev,
      ]);
      notify({ tone: "success", title: `${rows.length} student record(s) imported (Demo)` });
      return rows.length;
    },
    [notify]
  );

  const previewStudentSpreadsheet = useCallback(
    async (file: File, agentKey: string | null, columnMapping: Record<string, string>) => {
      return backendApi.previewStudentsFile(file, agentKey, columnMapping);
    },
    []
  );

  const uploadStudentSpreadsheet = useCallback(
    async (
      file: File,
      columnMapping: Record<string, string>,
      agentKey?: string | null,
      updateExistingProfiles = false
    ) => {
      const res = await backendApi.importStudentsFile(
        file,
        columnMapping,
        agentKey,
        updateExistingProfiles
      );
      const refreshed = await backendApi.getStudents();
      setStudents(refreshed);
      notify({
        tone: res.inserted > 0 || (res.updated ?? 0) > 0 ? "success" : "warning",
        title: `Import Complete: ${res.inserted} inserted, ${res.duplicate} duplicate, ${res.invalid} invalid`,
      });
      return res;
    },
    [notify]
  );

  const addProviderProfile: PlatformContextValue["addProviderProfile"] = useCallback(
    async (profile) => {
      if (dataMode === "backend") {
        const apiPayload = buildCreateProviderPayload(profile);
        try {
          await backendApi.createProviderProfile(apiPayload);
          const refreshed = await backendApi.getProviderProfiles();
          setProviderProfiles(refreshed);
          notify({
            tone: "success",
            title: "Provider profile persisted",
            message: "Credentials encrypted via backend master key.",
          });
        } catch (err) {
          const safeMsg = sanitizeProviderErrorMessage(err, profile.apiKey);
          notify({
            tone: "error",
            title: "Provider save failed",
            message: safeMsg,
          });
          throw new Error(safeMsg);
        }
        return;
      }

      const { apiKey: transientKey, maskedApiKey, ...safeFields } = profile;
      setProviderProfiles((prev) => [
        {
          ...safeFields,
          maskedApiKey:
            maskedApiKey || maskCredentialPreview(transientKey),
          id: `prof_${profile.category}_${Date.now()}`,
          lastTestedAt: null,
          lastTestResult: null,
        },
        ...prev,
      ]);
      notify({ tone: "success", title: "Provider profile added (Demo)" });
    },
    [dataMode, notify]
  );

  const updateProviderProfile: PlatformContextValue["updateProviderProfile"] = useCallback(
    async (id, patch) => {
      if (dataMode === "backend") {
        const apiPayload = buildUpdateProviderPayload(patch);
        try {
          await backendApi.updateProviderProfile(id, apiPayload);
          const refreshed = await backendApi.getProviderProfiles();
          setProviderProfiles(refreshed);
          notify({
            tone: "success",
            title: patch.apiKey?.trim()
              ? "Provider updated & credential rotated"
              : "Provider updated",
          });
        } catch (err) {
          const safeMsg = sanitizeProviderErrorMessage(err, patch.apiKey);
          notify({
            tone: "error",
            title: "Provider update failed",
            message: safeMsg,
          });
          throw new Error(safeMsg);
        }
        return;
      }

      const { apiKey: transientKey, ...safePatch } = patch;
      setProviderProfiles((prev) =>
        prev.map((p) => {
          if (p.id !== id) return p;
          return {
            ...p,
            ...safePatch,
            maskedApiKey:
              transientKey && transientKey.trim()
                ? maskCredentialPreview(transientKey)
                : p.maskedApiKey,
          };
        })
      );
      notify({ tone: "success", title: "Provider updated (Demo)" });
    },
    [dataMode, notify]
  );

  const deleteProviderProfile = useCallback(
    (id: string) => {
      if (dataMode === "backend") {
        void backendApi
          .deleteProviderProfile(id)
          .then(() => backendApi.getProviderProfiles().then(setProviderProfiles))
          .then(() => notify({ tone: "warning", title: "Provider profile deleted" }));
        return;
      }
      setProviderProfiles((prev) => prev.filter((p) => p.id !== id));
    },
    [dataMode, notify]
  );

  const setDefaultProviderProfile = useCallback(
    (category: ProviderCategory, id: string) => {
      if (dataMode === "backend") {
        void backendApi
          .setDefaultProvider(id)
          .then(() => backendApi.getProviderProfiles().then(setProviderProfiles))
          .then(() =>
            notify({
              tone: "success",
              title: `Default ${category.toUpperCase()} profile saved`,
              message: "Existing campaign snapshots stay unchanged.",
            })
          );
        return;
      }
      setProviderProfiles((prev) =>
        prev.map((p) =>
          p.category === category ? { ...p, isDefault: p.id === id } : p
        )
      );
    },
    [dataMode, notify]
  );

  const testProviderConnection = useCallback(
    async (id: string) => {
      if (dataMode === "backend") {
        try {
          const res = await backendApi.testProvider(id);
          setProviderProfiles((prev) =>
            prev.map((p) =>
              p.id === id
                ? { ...p, lastTestedAt: res.checkedAt, lastTestResult: res }
                : p
            )
          );
          notify({
            tone: res.ok ? "success" : "warning",
            title: res.ok ? "Simulated backend check OK" : "Not integrated yet",
            message: res.message,
          });
        } catch (err) {
          notify({
            tone: "error",
            title: "Test request failed",
            message: err instanceof Error ? err.message : "Error",
          });
        }
        return;
      }

      const target = providerProfiles.find((p) => p.id === id);
      if (!target) return;
      const result = await platformService.simulateProviderConnectionTest(target);
      setProviderProfiles((prev) =>
        prev.map((p) =>
          p.id === id
            ? { ...p, lastTestedAt: result.checkedAt, lastTestResult: result }
            : p
        )
      );
      notify({
        tone: result.ok ? "success" : "warning",
        title: result.ok ? "Demo test passed" : "Not connected",
        message: result.message,
      });
    },
    [dataMode, notify, providerProfiles]
  );

  const savePromptDraft = useCallback(
    (promptId: string, content: string, changeNote: string) => {
      if (dataMode === "backend") {
        void backendApi
          .savePromptDraft(promptId, content, changeNote)
          .then(() => backendApi.getPrompts().then(setPrompts))
          .then(() => notify({ tone: "info", title: "Draft version saved to PostgreSQL" }));
        return;
      }
      const now = new Date().toISOString();
      setPrompts((prev) =>
        prev.map((p) =>
          p.id === promptId
            ? {
                ...p,
                content,
                version: `v${p.versions.length + 1}.0-draft`,
                lastUpdated: now,
                status: "draft",
              }
            : p
        )
      );
    },
    [dataMode, notify]
  );

  const publishPromptVersion = useCallback(
    (promptId: string, content: string, changeNote: string) => {
      if (dataMode === "backend") {
        void backendApi
          .publishPrompt(promptId, content, changeNote)
          .then(() => backendApi.getPrompts().then(setPrompts))
          .then(() =>
            notify({
              tone: "success",
              title: "New prompt version published",
              message: "Historical versions & campaign snapshots preserved.",
            })
          );
        return;
      }
      const now = new Date().toISOString();
      setPrompts((prev) =>
        prev.map((p) =>
          p.id === promptId
            ? {
                ...p,
                content,
                version: `v${p.versions.length + 1}`,
                lastUpdated: now,
                status: "published",
              }
            : p
        )
      );
    },
    [dataMode, notify]
  );

  const restorePromptVersion = useCallback(
    (promptId: string, version: string) => {
      if (dataMode === "backend") {
        const promptObj = prompts.find((p) => p.id === promptId);
        const verObj = promptObj?.versions.find((v) => v.version === version) as
          | { versionId?: string }
          | undefined;
        if (verObj?.versionId) {
          void backendApi
            .restorePromptVersion(promptId, verObj.versionId)
            .then(() => backendApi.getPrompts().then(setPrompts))
            .then(() =>
              notify({ tone: "info", title: `Restored ${version} as new published version` })
            );
        }
        return;
      }
      setPrompts((prev) =>
        prev.map((p) => {
          if (p.id !== promptId) return p;
          const found = p.versions.find((v) => v.version === version);
          return found ? { ...p, content: found.content, version: found.version } : p;
        })
      );
    },
    [dataMode, notify, prompts]
  );

  const updatePlatformSettings = useCallback(
    (patch: Partial<PlatformSettings>) => {
      setSettings((prev) => (prev ? { ...prev, ...patch } : prev));
      if (dataMode === "backend") {
        void backendApi
          .updateSettings({ ...(settings || {}), ...patch })
          .then(() => notify({ tone: "success", title: "Platform settings saved to PostgreSQL" }));
        return;
      }
      notify({ tone: "success", title: "Demo settings updated" });
    },
    [dataMode, notify, settings]
  );

  return (
    <PlatformContext.Provider
      value={{
        loading,
        dataMode,
        backendError,
        retryBackendConnection: loadFromBackend,
        activateDemoMode,
        agents,
        agentSchemas,
        campaigns,
        students,
        providers,
        providerProfiles,
        prompts,
        callHistory,
        billingSummary,
        usageRecords,
        settings,
        datePreset,
        setDatePreset,
        toasts,
        notify,
        dismissToast,
        updateAgentConfig,
        createCampaign,
        updateCampaignStatus,
        addStudent,
        saveStudentAgentProfile,
        validateCampaignStudents,
        addStudentsBatch,
        previewStudentSpreadsheet,
        uploadStudentSpreadsheet,
        addProviderProfile,
        updateProviderProfile,
        deleteProviderProfile,
        setDefaultProviderProfile,
        testProviderConnection,
        savePromptDraft,
        publishPromptVersion,
        restorePromptVersion,
        updatePlatformSettings,
      }}
    >
      {children}
    </PlatformContext.Provider>
  );
}

export function usePlatform() {
  const ctx = useContext(PlatformContext);
  if (!ctx) {
    throw new Error("usePlatform must be used within a PlatformProvider");
  }
  return ctx;
}
