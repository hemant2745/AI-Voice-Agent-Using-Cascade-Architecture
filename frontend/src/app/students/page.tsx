"use client";

import React, { useMemo, useState } from "react";
import {
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Edit3,
  Search,
  Upload,
  UserPlus,
  AlertTriangle,
} from "lucide-react";
import { usePlatform } from "@/context/PlatformContext";
import {
  FALLBACK_AGENT_SCHEMAS,
  getStudentMissingFieldsForSchema,
  resolveStudentEffectiveValues,
} from "@/data/agentSchemas";
import { isValidIndianPhone, normalizeIndianPhone } from "@/services/fileParser";
import { DynamicFieldRenderer } from "@/components/agents/DynamicFieldRenderer";
import {
  StatusBadge,
  formatStatusLabel,
  statusToVariant,
} from "@/components/ui/Badges";
import { Modal } from "@/components/ui/Modal";
import { SpreadsheetUploader } from "@/components/students/SpreadsheetUploaderModal";
import type { AgentStudentSchema, FieldSchema, Student } from "@/types/platform";

const PAGE_SIZE = 7;

function buildInitialSchemaValues(schema: AgentStudentSchema): Record<string, unknown> {
  const initial: Record<string, unknown> = {};
  for (const field of schema.fields) {
    initial[field.key] = field.default_value ?? (field.nullable ? null : "");
  }
  return initial;
}

function formatCellValue(field: FieldSchema, raw: unknown): string {
  if (raw === null || raw === undefined || raw === "") {
    return field.field_type === "boolean" && field.nullable ? "Unknown" : "—";
  }
  if (typeof raw === "boolean") {
    return raw ? "Yes" : "No";
  }
  if (Array.isArray(raw)) {
    return raw.length > 0 ? raw.join(", ") : "—";
  }
  return String(raw);
}

export default function StudentsPage() {
  const {
    dataMode,
    students,
    agents,
    agentSchemas,
    campaigns,
    addStudent,
    saveStudentAgentProfile,
    addStudentsBatch,
    uploadStudentSpreadsheet,
    loading,
  } = usePlatform();

  const [search, setSearch] = useState("");
  const [agentFilter, setAgentFilter] = useState("all");
  const [campaignFilter, setCampaignFilter] = useState("all");
  const [page, setPage] = useState(1);

  const [uploadOpen, setUploadOpen] = useState(false);
  const [addOpen, setAddOpen] = useState(false);
  const [detailStudent, setDetailStudent] = useState<Student | null>(null);
  const [editingStudent, setEditingStudent] = useState<Student | null>(null);
  const [editAgentKey, setEditAgentKey] = useState("sara_post_admission");
  const [editValues, setEditValues] = useState<Record<string, unknown>>({});
  const [editFieldErrors, setEditFieldErrors] = useState<Record<string, string>>({});
  const [editErrorBanner, setEditErrorBanner] = useState<string | null>(null);
  const [savingEdit, setSavingEdit] = useState(false);

  // Agent-driven manual entry form state
  const [targetAgentId, setTargetAgentId] = useState("sara_post_admission");
  const [formValues, setFormValues] = useState<Record<string, unknown>>(() =>
    buildInitialSchemaValues(FALLBACK_AGENT_SCHEMAS.sara_post_admission)
  );
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [savingNew, setSavingNew] = useState(false);

  const activeAddSchema: AgentStudentSchema =
    agentSchemas[targetAgentId] ||
    FALLBACK_AGENT_SCHEMAS[targetAgentId] ||
    FALLBACK_AGENT_SCHEMAS.sara_post_admission;

  const activeEditSchema: AgentStudentSchema =
    agentSchemas[editAgentKey] ||
    FALLBACK_AGENT_SCHEMAS[editAgentKey] ||
    FALLBACK_AGENT_SCHEMAS.sara_post_admission;

  const activeTableSchema: AgentStudentSchema | null =
    agentFilter !== "all"
      ? agentSchemas[agentFilter] || FALLBACK_AGENT_SCHEMAS[agentFilter] || null
      : null;

  const dynamicTableColumns = useMemo(() => {
    if (!activeTableSchema) return [];
    return activeTableSchema.fields.filter(
      (f) => f.show_in_table && f.key !== "student_name" && f.key !== "phone_number"
    );
  }, [activeTableSchema]);

  const existingPhones = useMemo(
    () => new Set(students.map((s) => normalizeIndianPhone(s.phoneNumber).slice(-10))),
    [students]
  );

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return students.filter((s) => {
      if (agentFilter !== "all") {
        const hasExplicitProfile = Boolean(s.agentProfiles?.[agentFilter]);
        if (!hasExplicitProfile && s.agentId !== agentFilter) {
          // Show any DB student if searching or if they have overlapping fields, otherwise filter cleanly
          if (Object.keys(s.agentProfiles || {}).length > 0) return false;
        }
      }
      if (campaignFilter !== "all" && s.campaignId !== campaignFilter) return false;
      if (!q) return true;
      return (
        s.studentName.toLowerCase().includes(q) ||
        s.phoneNumber.toLowerCase().includes(q) ||
        s.course.toLowerCase().includes(q) ||
        s.university.toLowerCase().includes(q)
      );
    });
  }, [students, search, agentFilter, campaignFilter]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const currentPage = Math.min(page, totalPages);
  const pageRows = filtered.slice(
    (currentPage - 1) * PAGE_SIZE,
    currentPage * PAGE_SIZE
  );

  const handleOpenAddModal = () => {
    const initialKey =
      agentFilter !== "all" ? agentFilter : agents[0]?.id || "sara_post_admission";
    const schema =
      agentSchemas[initialKey] ||
      FALLBACK_AGENT_SCHEMAS[initialKey] ||
      FALLBACK_AGENT_SCHEMAS.sara_post_admission;
    setTargetAgentId(initialKey);
    setFormValues(buildInitialSchemaValues(schema));
    setFieldErrors({});
    setFormError(null);
    setAddOpen(true);
  };

  const handleTargetAgentChange = (nextKey: string) => {
    const schema =
      agentSchemas[nextKey] ||
      FALLBACK_AGENT_SCHEMAS[nextKey] ||
      FALLBACK_AGENT_SCHEMAS.sara_post_admission;
    setTargetAgentId(nextKey);
    setFormValues((prev) => ({
      ...buildInitialSchemaValues(schema),
      student_name: prev.student_name ?? "",
      phone_number: prev.phone_number ?? "",
      email: prev.email ?? "",
    }));
    setFieldErrors({});
    setFormError(null);
  };

  const validateClientValues = (
    schema: AgentStudentSchema,
    vals: Record<string, unknown>,
    skipPhoneFormatCheck = false
  ): Record<string, string> => {
    const errs: Record<string, string> = {};
    for (const f of schema.fields) {
      const val = vals[f.key];
      const strVal = val === null || val === undefined ? "" : String(val).trim();
      if (f.required && !strVal) {
        errs[f.key] = `${f.label} is required for ${schema.display_name}.`;
        continue;
      }
      if (f.key === "phone_number" && strVal && !skipPhoneFormatCheck) {
        if (!isValidIndianPhone(strVal)) {
          errs[f.key] = "Enter a valid Indian mobile number (+91-9XXXXXXXXX).";
        }
      }
      if (f.field_type === "url" && strVal && !/^https?:\/\/\S+$/i.test(strVal)) {
        errs[f.key] = "URL must start with http:// or https://.";
      }
    }
    return errs;
  };

  const handleManualSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);
    const errs = validateClientValues(activeAddSchema, formValues);
    setFieldErrors(errs);
    if (Object.keys(errs).length > 0) {
      setFormError("Complete all highlighted required fields before saving.");
      return;
    }

    const coreCourse = String(
      formValues.program_name || formValues.course_name || ""
    ).trim();
    const coreUniv = String(
      formValues.university_name || formValues.preferred_university || ""
    ).trim();
    const coreQual = String(formValues.qualification || "").trim();
    const coreSpec = String(formValues.specialization || "").trim();

    setSavingNew(true);
    try {
      await addStudent(
        {
          studentName: String(formValues.student_name || "").trim(),
          phoneNumber: String(formValues.phone_number || "").trim(),
          email: String(formValues.email || "").trim(),
          course: coreCourse || "Unspecified",
          university: coreUniv || "Unassigned",
          qualification: coreQual || "Unspecified",
          specialization: coreSpec,
          campaignId: null,
          campaignName: "Manual Entry",
          agentId: targetAgentId,
          additionalData: {},
        },
        formValues
      );
      setAddOpen(false);
    } catch (err) {
      setFormError(
        err instanceof Error ? err.message : "Backend rejected student payload."
      );
    } finally {
      setSavingNew(false);
    }
  };

  const handleOpenEditProfile = (stu: Student, e: React.MouseEvent) => {
    e.stopPropagation();
    const initialKey =
      agentFilter !== "all"
        ? agentFilter
        : Object.keys(stu.agentProfiles || {})[0] || stu.agentId || "sara_post_admission";
    const schema =
      agentSchemas[initialKey] ||
      FALLBACK_AGENT_SCHEMAS[initialKey] ||
      FALLBACK_AGENT_SCHEMAS.sara_post_admission;
    const effective = resolveStudentEffectiveValues(stu, initialKey);
    const merged: Record<string, unknown> = {
      ...buildInitialSchemaValues(schema),
      ...effective,
    };
    setEditingStudent(stu);
    setEditAgentKey(initialKey);
    setEditValues(merged);
    setEditFieldErrors({});
    setEditErrorBanner(null);
  };

  const handleEditAgentSwitch = (nextKey: string) => {
    if (!editingStudent) return;
    const schema =
      agentSchemas[nextKey] ||
      FALLBACK_AGENT_SCHEMAS[nextKey] ||
      FALLBACK_AGENT_SCHEMAS.sara_post_admission;
    const effective = resolveStudentEffectiveValues(editingStudent, nextKey);
    setEditAgentKey(nextKey);
    setEditValues({
      ...buildInitialSchemaValues(schema),
      ...effective,
    });
    setEditFieldErrors({});
    setEditErrorBanner(null);
  };

  const handleSaveEditProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editingStudent) return;
    setEditErrorBanner(null);
    const errs = validateClientValues(activeEditSchema, editValues, true);
    setEditFieldErrors(errs);
    if (Object.keys(errs).length > 0) {
      setEditErrorBanner("Complete all required fields for the selected agent.");
      return;
    }

    setSavingEdit(true);
    try {
      const profilePayload = { ...editValues };
      delete profilePayload.student_name;
      delete profilePayload.phone_number;
      await saveStudentAgentProfile(
        editingStudent.id,
        editAgentKey,
        profilePayload,
        true
      );
      setEditingStudent(null);
    } catch (err) {
      setEditErrorBanner(
        err instanceof Error ? err.message : "Failed to save agent profile."
      );
    } finally {
      setSavingEdit(false);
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
            Student Data Registry ({students.length} Records)
          </h2>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Agent-aware student profiles: required and optional fields adapt automatically to each AI voice agent while keeping multi-agent contexts independent.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setUploadOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            <Upload className="h-3.5 w-3.5 text-[#1764B1] dark:text-sky-400" />
            Upload CSV / Excel
          </button>
          <button
            type="button"
            onClick={handleOpenAddModal}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#1764B1] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#124B87] dark:bg-sky-600 dark:hover:bg-sky-500"
          >
            <UserPlus className="h-3.5 w-3.5" />
            Add Student
          </button>
        </div>
      </div>

      {/* Filters */}
      <div className="grid grid-cols-1 gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900 md:grid-cols-3">
        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            type="text"
            placeholder="Search name, phone, course, university..."
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            className="w-full rounded-lg border border-slate-200 bg-white py-2 pl-9 pr-3 text-xs text-slate-800 focus:border-[#1764B1] focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
          />
        </div>
        <select
          aria-label="Filter students by agent"
          value={agentFilter}
          onChange={(e) => {
            setAgentFilter(e.target.value);
            setPage(1);
          }}
          className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
        >
          <option value="all">All Agents (Unified Registry View)</option>
          {agents.map((a) => (
            <option key={a.id} value={a.id}>
              {a.displayName} (Agent Columns)
            </option>
          ))}
        </select>
        <select
          aria-label="Filter students by campaign"
          value={campaignFilter}
          onChange={(e) => {
            setCampaignFilter(e.target.value);
            setPage(1);
          }}
          className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
        >
          <option value="all">All Campaigns</option>
          {campaigns.map((c) => (
            <option key={c.id} value={c.id}>
              {c.name}
            </option>
          ))}
        </select>
      </div>

      {/* Agent Schema Banner when agent filter is selected */}
      {activeTableSchema && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-blue-200 bg-blue-50/70 px-4 py-2.5 text-xs text-[#124B87] dark:border-sky-800/70 dark:bg-sky-950/40 dark:text-sky-200">
          <div>
            <strong>{activeTableSchema.display_name}</strong> Schema v
            {activeTableSchema.schema_version} — Displaying columns tailored to this agent.{" "}
            <span className="opacity-80">{activeTableSchema.description}</span>
          </div>
          <span className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-semibold text-[#1764B1] shadow-2xs dark:bg-slate-900 dark:text-sky-300">
            Required: {activeTableSchema.required_fields.length}
          </span>
        </div>
      )}

      {/* Table */}
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
            <thead className="bg-slate-50 text-left font-semibold text-slate-600 dark:bg-slate-800/60 dark:text-slate-300">
              <tr>
                <th className="px-4 py-3">Student Name</th>
                <th className="px-4 py-3">Phone</th>
                {activeTableSchema ? (
                  <>
                    {dynamicTableColumns.map((col) => (
                      <th key={col.key} className="px-4 py-3">
                        {col.label}
                      </th>
                    ))}
                    <th className="px-4 py-3">Readiness</th>
                  </>
                ) : (
                  <>
                    <th className="px-4 py-3">Course &amp; University</th>
                    <th className="px-4 py-3">Qualification</th>
                    <th className="px-4 py-3">Configured Profiles</th>
                  </>
                )}
                <th className="px-4 py-3">Call Status</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
              {pageRows.length === 0 ? (
                <tr>
                  <td
                    colSpan={activeTableSchema ? dynamicTableColumns.length + 5 : 7}
                    className="px-4 py-8 text-center text-slate-500 dark:text-slate-400"
                  >
                    No student records match the current filters.
                  </td>
                </tr>
              ) : (
                pageRows.map((stu) => {
                  const effective = activeTableSchema
                    ? resolveStudentEffectiveValues(stu, activeTableSchema.agent_key)
                    : {};
                  const missingForFilter = activeTableSchema
                    ? getStudentMissingFieldsForSchema(stu, activeTableSchema)
                    : [];
                  const profileKeys = Object.keys(stu.agentProfiles || {});

                  return (
                    <tr
                      key={stu.id}
                      onClick={() => setDetailStudent(stu)}
                      className="cursor-pointer hover:bg-blue-50/50 dark:hover:bg-slate-800/50"
                    >
                      <td className="px-4 py-3 font-semibold text-[#1764B1] dark:text-sky-400">
                        {stu.studentName}
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-700 dark:text-slate-300">
                        {stu.phoneNumber}
                      </td>
                      {activeTableSchema ? (
                        <>
                          {dynamicTableColumns.map((col) => (
                            <td
                              key={col.key}
                              className="px-4 py-3 text-slate-700 dark:text-slate-300"
                            >
                              {formatCellValue(col, effective[col.key])}
                            </td>
                          ))}
                          <td className="px-4 py-3">
                            {missingForFilter.length === 0 ? (
                              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300">
                                <CheckCircle2 className="h-3 w-3" /> Complete
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-800 dark:bg-amber-950/60 dark:text-amber-300">
                                <AlertTriangle className="h-3 w-3" /> Missing{" "}
                                {missingForFilter.length}
                              </span>
                            )}
                          </td>
                        </>
                      ) : (
                        <>
                          <td className="px-4 py-3">
                            <div className="font-medium text-slate-900 dark:text-slate-100">
                              {stu.course || "—"}
                            </div>
                            <div className="text-[11px] text-slate-500 dark:text-slate-400">
                              {stu.university || "—"}
                            </div>
                          </td>
                          <td className="px-4 py-3 text-slate-700 dark:text-slate-300">
                            {stu.qualification || "—"}
                          </td>
                          <td className="px-4 py-3">
                            <div className="flex flex-wrap gap-1">
                              {(profileKeys.length > 0 ? profileKeys : [stu.agentId]).map(
                                (pk) => (
                                  <span
                                    key={pk}
                                    className="rounded-md bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-700 dark:bg-slate-800 dark:text-slate-300"
                                  >
                                    {pk}
                                  </span>
                                )
                              )}
                            </div>
                          </td>
                        </>
                      )}
                      <td className="px-4 py-3">
                        <StatusBadge variant={statusToVariant(stu.callStatus)}>
                          {formatStatusLabel(stu.callStatus)}
                        </StatusBadge>
                      </td>
                      <td className="px-4 py-3 text-right">
                        <button
                          type="button"
                          onClick={(e) => handleOpenEditProfile(stu, e)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
                        >
                          <Edit3 className="h-3 w-3" /> Edit Profile
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        <div className="flex items-center justify-between border-t border-slate-200 px-4 py-3 text-xs text-slate-600 dark:border-slate-800 dark:text-slate-400">
          <span>
            Showing {pageRows.length} of {filtered.length} student(s)
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={currentPage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:hover:bg-slate-800"
            >
              <ChevronLeft className="h-3.5 w-3.5" /> Prev
            </button>
            <span>
              Page {currentPage} / {totalPages}
            </span>
            <button
              type="button"
              disabled={currentPage >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:hover:bg-slate-800"
            >
              Next <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Upload CSV/Excel Modal */}
      <Modal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        title="Upload Student CSV / Excel"
        subtitle="Select target AI agent, map columns dynamically, preview validation, and import verified student profiles."
        maxWidthClass="max-w-4xl"
      >
        <SpreadsheetUploader
          existingPhones={existingPhones}
          initialAgentKey={agentFilter !== "all" ? agentFilter : "sara_post_admission"}
          onConfirmRows={async (
            validRows,
            _fileName,
            rawFile,
            columnMapping,
            selectedAgentKey,
            updateExisting
          ) => {
            if (dataMode === "backend" && rawFile && columnMapping) {
              await uploadStudentSpreadsheet(
                rawFile,
                columnMapping,
                selectedAgentKey || null,
                Boolean(updateExisting)
              );
              setUploadOpen(false);
              return;
            }
            addStudentsBatch(
              validRows.map((r) => ({
                studentName: r.studentName,
                phoneNumber: r.phoneNumber,
                email: r.email,
                course: r.course || "Online Program",
                university: r.university || "Unassigned",
                qualification: r.qualification || "Unspecified",
                specialization: String(r.agentData?.specialization || ""),
                campaignId: null,
                campaignName: "CSV/Excel Import",
                agentId: selectedAgentKey || (agentFilter !== "all" ? agentFilter : "pre_admission"),
                agentProfiles: selectedAgentKey
                  ? {
                      [selectedAgentKey]: {
                        student_id: "pending",
                        agent_key: selectedAgentKey,
                        schema_version: "4e.1",
                        profile_data: r.agentData || {},
                        is_complete: true,
                        missing_required_fields: [],
                      },
                    }
                  : undefined,
              }))
            );
            setUploadOpen(false);
          }}
        />
      </Modal>

      {/* Dynamic Manual Entry Modal */}
      <Modal
        open={addOpen}
        onClose={() => setAddOpen(false)}
        title="Add Student (Agent-Aware Schema)"
        subtitle="Form fields and required checks adjust immediately based on the selected AI agent."
        maxWidthClass="max-w-2xl"
      >
        <form onSubmit={handleManualSubmit} className="space-y-4 text-xs">
          <label className="block">
            <span className="font-semibold text-slate-700 dark:text-slate-200">
              Target AI Voice Agent *
            </span>
            <select
              value={targetAgentId}
              onChange={(e) => handleTargetAgentChange(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
            >
              {agents.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.displayName} ({a.id})
                </option>
              ))}
            </select>
            <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
              {activeAddSchema.description}
            </p>
          </label>

          <DynamicFieldRenderer
            schema={activeAddSchema}
            values={formValues}
            onChange={(key, value) => {
              setFormValues((prev) => ({ ...prev, [key]: value }));
              if (fieldErrors[key]) {
                setFieldErrors((prev) => {
                  const next = { ...prev };
                  delete next[key];
                  return next;
                });
              }
            }}
            fieldErrors={fieldErrors}
          />

          {formError && (
            <p className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 font-medium text-rose-700 dark:border-rose-800 dark:bg-rose-950/40 dark:text-rose-300">
              {formError}
            </p>
          )}
          <div className="flex justify-end gap-2 border-t border-slate-200 pt-3 dark:border-slate-800">
            <button
              type="button"
              onClick={() => setAddOpen(false)}
              className="rounded-lg border border-slate-200 px-4 py-2 text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={savingNew}
              className="rounded-lg bg-[#1764B1] px-4 py-2 font-semibold text-white hover:bg-[#124B87] disabled:opacity-50 dark:bg-sky-600 dark:hover:bg-sky-500"
            >
              {savingNew ? "Saving..." : "Save Student"}
            </button>
          </div>
        </form>
      </Modal>

      {/* Edit Multi-Agent Profile Modal */}
      <Modal
        open={Boolean(editingStudent)}
        onClose={() => setEditingStudent(null)}
        title={`Edit Agent Profile — ${editingStudent?.studentName ?? ""}`}
        subtitle="Each agent maintains an isolated profile on the student record. Updating one agent never clears another agent's context."
        maxWidthClass="max-w-2xl"
      >
        {editingStudent && (
          <form onSubmit={handleSaveEditProfile} className="space-y-4 text-xs">
            <label className="block">
              <span className="font-semibold text-slate-700 dark:text-slate-200">
                Agent Context Profile
              </span>
              <select
                value={editAgentKey}
                onChange={(e) => handleEditAgentSwitch(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
              >
                {agents.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.displayName}
                  </option>
                ))}
              </select>
            </label>

            <DynamicFieldRenderer
              schema={activeEditSchema}
              values={editValues}
              onChange={(key, value) =>
                setEditValues((prev) => ({ ...prev, [key]: value }))
              }
              fieldErrors={editFieldErrors}
            />

            {editErrorBanner && (
              <p className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 font-medium text-rose-700 dark:border-rose-800 dark:bg-rose-950/40 dark:text-rose-300">
                {editErrorBanner}
              </p>
            )}
            <div className="flex justify-end gap-2 border-t border-slate-200 pt-3 dark:border-slate-800">
              <button
                type="button"
                onClick={() => setEditingStudent(null)}
                className="rounded-lg border border-slate-200 px-4 py-2 text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={savingEdit}
                className="rounded-lg bg-[#1764B1] px-4 py-2 font-semibold text-white hover:bg-[#124B87] disabled:opacity-50 dark:bg-sky-600 dark:hover:bg-sky-500"
              >
                {savingEdit ? "Updating..." : "Save Agent Profile"}
              </button>
            </div>
          </form>
        )}
      </Modal>

      {/* Student Detail Modal */}
      <Modal
        open={Boolean(detailStudent)}
        onClose={() => setDetailStudent(null)}
        title={detailStudent?.studentName ?? "Student Details"}
        subtitle="Unified Student Identity & Agent Profiles"
        maxWidthClass="max-w-xl"
      >
        {detailStudent && (
          <div className="space-y-4 text-xs">
            <dl className="grid grid-cols-2 gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-900/60">
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Phone</dt>
                <dd className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                  {detailStudent.phoneNumber}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Email</dt>
                <dd className="text-slate-900 dark:text-slate-100">
                  {detailStudent.email || "—"}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Course</dt>
                <dd className="font-semibold text-slate-900 dark:text-slate-100">
                  {detailStudent.course || "—"}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">University</dt>
                <dd className="text-slate-900 dark:text-slate-100">
                  {detailStudent.university || "—"}
                </dd>
              </div>
            </dl>

            <div className="space-y-2">
              <h4 className="font-semibold text-slate-800 dark:text-slate-200">
                Agent-Specific Profiles
              </h4>
              {Object.keys(detailStudent.agentProfiles || {}).length === 0 ? (
                <p className="text-slate-500 dark:text-slate-400">
                  No agent-specific profile overrides saved yet. Use &quot;Edit Profile&quot; to attach context for any agent.
                </p>
              ) : (
                Object.values(detailStudent.agentProfiles || {}).map((prof) => (
                  <div
                    key={prof.agent_key}
                    className="rounded-lg border border-slate-200 p-3 dark:border-slate-800"
                  >
                    <div className="mb-1.5 flex items-center justify-between">
                      <span className="font-semibold text-[#1764B1] dark:text-sky-400">
                        {prof.agent_key}
                      </span>
                      <StatusBadge variant={prof.is_complete ? "green" : "yellow"}>
                        {prof.is_complete ? "Complete" : "Incomplete"}
                      </StatusBadge>
                    </div>
                    <pre className="overflow-x-auto rounded bg-slate-50 p-2 text-[11px] text-slate-700 dark:bg-slate-950 dark:text-slate-300">
                      {JSON.stringify(prof.profile_data, null, 2)}
                    </pre>
                  </div>
                ))
              )}
            </div>
          </div>
        )}
      </Modal>
    </div>
  );
}
