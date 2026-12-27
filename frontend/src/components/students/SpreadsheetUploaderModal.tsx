"use client";

import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Edit3,
  FileSpreadsheet,
  Upload,
  XCircle,
} from "lucide-react";
import { usePlatform } from "@/context/PlatformContext";
import { FALLBACK_AGENT_SCHEMAS } from "@/data/agentSchemas";
import {
  ParsedFilePreview,
  StudentValidationRow,
  autoMapHeadersToAgentSchema,
  buildCsvFileFromRows,
  getSampleCsvForAgent,
  parseCsvText,
  parseStudentSpreadsheetFile,
  validateAgentMappedRows,
} from "@/services/fileParser";
import { StatusBadge, statusToVariant } from "@/components/ui/Badges";
import type { AgentStudentSchema } from "@/types/platform";

interface SpreadsheetUploaderProps {
  existingPhones: Set<string>;
  initialAgentKey?: string;
  lockAgentSelection?: boolean;
  onConfirmRows: (
    validRows: StudentValidationRow[],
    fileName: string,
    rawFile?: File | null,
    columnMapping?: Record<string, string>,
    agentKey?: string,
    updateExisting?: boolean
  ) => void | Promise<void>;
  submitLabel?: string;
}

export function SpreadsheetUploader({
  existingPhones,
  initialAgentKey = "sara_post_admission",
  lockAgentSelection = false,
  onConfirmRows,
  submitLabel = "Import Valid Records",
}: SpreadsheetUploaderProps) {
  const { dataMode, agents, agentSchemas, previewStudentSpreadsheet } = usePlatform();

  const [targetAgentKey, setTargetAgentKey] = useState(initialAgentKey);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<ParsedFilePreview | null>(null);
  const [rowsEdited, setRowsEdited] = useState(false);
  const [editingRowNumber, setEditingRowNumber] = useState<number | null>(null);
  const [editDraft, setEditDraft] = useState<Record<string, string>>({});
  const [columnMapping, setColumnMapping] = useState<Record<string, string>>({});
  const [updateExisting, setUpdateExisting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const schema: AgentStudentSchema =
    agentSchemas[targetAgentKey] ||
    FALLBACK_AGENT_SCHEMAS[targetAgentKey] ||
    FALLBACK_AGENT_SCHEMAS.sara_post_admission;

  const syncWithBackendPreview = async (
    file: File,
    agentKey: string,
    mapping: Record<string, string>
  ) => {
    if (dataMode !== "backend") return;
    try {
      const res = await previewStudentSpreadsheet(file, agentKey, mapping);
      setColumnMapping(res.applied_mapping);
      if (res.headers.length > 0 && (!preview || preview.headers.length === 0)) {
        setPreview({
          fileName: res.filename,
          fileType: res.filename.toLowerCase().endsWith(".xlsx") ? "xlsx" : "csv",
          headers: res.headers,
          rows: res.rows.map((r) => ({
            rowNumber: r.row_number,
            raw: Object.fromEntries(
              Object.entries(r.normalized_preview || {}).map(([k, v]) => [
                k,
                v === null || v === undefined ? "" : String(v),
              ])
            ),
          })),
          notice: null,
        });
      }
    } catch {
      // Client parsed preview remains authoritative locally if backend preview is offline
    }
  };

  const applyParsedPreview = (
    parsed: ParsedFilePreview,
    nextSchema: AgentStudentSchema,
    fileObj: File | null
  ) => {
    setPreview(parsed);
    setRowsEdited(false);
    setEditingRowNumber(null);
    const autoMap = autoMapHeadersToAgentSchema(parsed.headers, nextSchema);
    setColumnMapping(autoMap);
    if (fileObj && dataMode === "backend") {
      void syncWithBackendPreview(fileObj, nextSchema.agent_key, autoMap);
    }
  };

  const handleAgentChange = (nextKey: string) => {
    setTargetAgentKey(nextKey);
    const nextSchema =
      agentSchemas[nextKey] ||
      FALLBACK_AGENT_SCHEMAS[nextKey] ||
      FALLBACK_AGENT_SCHEMAS.sara_post_admission;
    if (preview) {
      const autoMap = autoMapHeadersToAgentSchema(preview.headers, nextSchema);
      setColumnMapping(autoMap);
      if (selectedFile && dataMode === "backend" && !rowsEdited) {
        void syncWithBackendPreview(selectedFile, nextKey, autoMap);
      }
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    setSelectedFile(file);
    try {
      const parsed = await parseStudentSpreadsheetFile(file);
      applyParsedPreview(parsed, schema, file);
    } catch (err) {
      setPreview(null);
      setErrorMsg(err instanceof Error ? err.message : "Failed to parse file.");
    }
  };

  const handleLoadSample = () => {
    setErrorMsg(null);
    const csvText = getSampleCsvForAgent(targetAgentKey);
    const file = new File([csvText], `sample_${targetAgentKey}.csv`, {
      type: "text/csv",
    });
    setSelectedFile(file);
    const parsed = parseCsvText(file.name, csvText);
    applyParsedPreview(parsed, schema, file);
  };

  const handleMappingChange = (fieldKey: string, headerVal: string) => {
    const next = { ...columnMapping, [fieldKey]: headerVal };
    if (!headerVal) delete next[fieldKey];
    setColumnMapping(next);
  };

  const startEditRow = (rowNumber: number) => {
    const target = preview?.rows.find((r) => r.rowNumber === rowNumber);
    if (!target) return;
    setEditingRowNumber(rowNumber);
    setEditDraft({ ...target.raw });
  };

  const saveEditRow = () => {
    if (!preview || editingRowNumber === null) return;
    const updatedRows = preview.rows.map((r) =>
      r.rowNumber === editingRowNumber ? { ...r, raw: { ...editDraft } } : r
    );
    setPreview({ ...preview, rows: updatedRows });
    setRowsEdited(true);
    setEditingRowNumber(null);
  };

  const validatedRows = useMemo(() => {
    if (!preview || preview.rows.length === 0) return [];
    return validateAgentMappedRows(preview.rows, schema, columnMapping, existingPhones);
  }, [preview, schema, columnMapping, existingPhones]);

  const counts = useMemo(() => {
    let valid = 0;
    let duplicate = 0;
    let invalid = 0;
    for (const r of validatedRows) {
      if (r.status === "valid") valid += 1;
      else if (r.status === "warning") duplicate += 1;
      else invalid += 1;
    }
    return { valid, duplicate, invalid, total: validatedRows.length };
  }, [validatedRows]);

  const importableRows = validatedRows.filter(
    (r) => r.status === "valid" || (updateExisting && r.status === "warning")
  );

  const sortedFields = useMemo(
    () => [
      ...schema.fields.filter((f) => f.required),
      ...schema.fields.filter((f) => !f.required),
    ],
    [schema]
  );

  return (
    <div className="space-y-4 text-xs">
      {/* Target Agent Selector */}
      <div className="rounded-xl border border-blue-200 bg-blue-50/70 p-3 dark:border-sky-800/70 dark:bg-sky-950/30">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="font-semibold text-[#124B87] dark:text-sky-200">
              Target Agent Schema ({schema.display_name})
            </div>
            <p className="text-[11px] text-slate-600 dark:text-slate-300">
              Uploaded rows are parsed locally and validated against this agent&apos;s required fields (v{schema.schema_version}).
            </p>
          </div>
          <select
            disabled={lockAgentSelection}
            value={targetAgentKey}
            onChange={(e) => handleAgentChange(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 disabled:opacity-70 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
          >
            {agents.map((a) => (
              <option key={a.id} value={a.id}>
                {a.displayName}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Upload Dropzone */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-dashed border-slate-300 bg-slate-50/70 p-4 dark:border-slate-700 dark:bg-slate-900/60">
        <div className="flex items-center gap-3">
          <FileSpreadsheet className="h-7 w-7 text-[#1764B1] dark:text-sky-400" />
          <div>
            <div className="font-semibold text-slate-900 dark:text-slate-100">
              Upload Student CSV or Excel (.csv / .xlsx)
            </div>
            <div className="text-[11px] text-slate-500 dark:text-slate-400">
              Required columns: {schema.fields.filter((f) => f.required).map((f) => f.label).join(", ")}
            </div>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleLoadSample}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-medium text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            Load {schema.agent_key} Sample CSV
          </button>
          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-[#1764B1] px-3 py-1.5 font-semibold text-white hover:bg-[#124B87] dark:bg-sky-600 dark:hover:bg-sky-500">
            <Upload className="h-3.5 w-3.5" />
            Choose File
            <input
              type="file"
              accept=".csv,.xlsx"
              onChange={handleFileChange}
              className="hidden"
            />
          </label>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-rose-700 dark:border-rose-800 dark:bg-rose-950/40 dark:text-rose-300">
          {errorMsg}
        </div>
      )}

      {preview && (
        <>
          {/* Dynamic Agent Column Mapping */}
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
              <div className="font-semibold text-slate-800 dark:text-slate-200">
                Column Mapping — {preview.fileName} ({preview.fileType.toUpperCase()})
              </div>
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-slate-600 dark:text-slate-300">
                <input
                  type="checkbox"
                  checked={updateExisting}
                  onChange={(e) => setUpdateExisting(e.target.checked)}
                  className="rounded border-slate-300"
                />
                Update this agent&apos;s profile when phone number already exists
              </label>
            </div>
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
              {sortedFields.map((field) => (
                <label key={field.key} className="block">
                  <span className="font-medium text-slate-600 dark:text-slate-300">
                    {field.label}
                    {field.required && <span className="ml-0.5 text-rose-600">*</span>}
                  </span>
                  <select
                    value={columnMapping[field.key] || ""}
                    onChange={(e) => handleMappingChange(field.key, e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                  >
                    <option value="">-- Not Mapped --</option>
                    {preview.headers.map((h) => (
                      <option key={h} value={h}>
                        {h}
                      </option>
                    ))}
                  </select>
                </label>
              ))}
            </div>
          </div>

          {/* Summary Badges */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-slate-900/70">
            <div className="flex flex-wrap gap-3">
              <span className="inline-flex items-center gap-1 font-semibold text-slate-700 dark:text-slate-200">
                Total: {counts.total}
              </span>
              <span className="inline-flex items-center gap-1 font-semibold text-emerald-700 dark:text-emerald-400">
                <CheckCircle2 className="h-3.5 w-3.5" /> {counts.valid} Ready
              </span>
              <span className="inline-flex items-center gap-1 font-semibold text-amber-700 dark:text-amber-400">
                <AlertTriangle className="h-3.5 w-3.5" /> {counts.duplicate} Duplicate
              </span>
              <span className="inline-flex items-center gap-1 font-semibold text-rose-700 dark:text-rose-400">
                <XCircle className="h-3.5 w-3.5" /> {counts.invalid} Rejected / Incomplete
              </span>
            </div>
            {rowsEdited && (
              <span className="text-[11px] font-medium text-[#1764B1] dark:text-sky-400">
                Row edits applied in preview
              </span>
            )}
          </div>

          {/* Inline Row Correction Panel */}
          {editingRowNumber !== null && (
            <div className="rounded-xl border border-amber-300 bg-amber-50/70 p-3 dark:border-amber-700 dark:bg-amber-950/40">
              <div className="mb-2 flex items-center justify-between">
                <span className="font-semibold text-amber-900 dark:text-amber-200">
                  Correct Row #{editingRowNumber}
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => setEditingRowNumber(null)}
                    className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-[11px] text-slate-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    onClick={saveEditRow}
                    className="rounded-md bg-[#1764B1] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#124B87] dark:bg-sky-600"
                  >
                    Apply Row Fix
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                {preview.headers.map((h) => (
                  <label key={h} className="block">
                    <span className="text-[11px] font-medium text-slate-700 dark:text-slate-300">
                      {h}
                    </span>
                    <input
                      type="text"
                      value={editDraft[h] ?? ""}
                      onChange={(e) =>
                        setEditDraft((prev) => ({ ...prev, [h]: e.target.value }))
                      }
                      className="mt-0.5 w-full rounded-md border border-slate-300 bg-white px-2 py-1 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                    />
                  </label>
                ))}
              </div>
            </div>
          )}

          {/* Row Validation Table */}
          <div className="max-h-60 overflow-auto rounded-xl border border-slate-200 dark:border-slate-800">
            <table className="min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
              <thead className="sticky top-0 bg-slate-50 text-left font-semibold text-slate-600 dark:bg-slate-800 dark:text-slate-200">
                <tr>
                  <th className="px-3 py-2">Row</th>
                  <th className="px-3 py-2">Student Name</th>
                  <th className="px-3 py-2">Phone</th>
                  <th className="px-3 py-2">Context</th>
                  <th className="px-3 py-2">Status</th>
                  <th className="px-3 py-2">Validation Details</th>
                  <th className="px-3 py-2 text-right">Fix</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {validatedRows.slice(0, 50).map((row) => (
                  <tr
                    key={row.rowNumber}
                    className="hover:bg-slate-50 dark:hover:bg-slate-800/50"
                  >
                    <td className="px-3 py-2 text-slate-500">#{row.rowNumber}</td>
                    <td className="px-3 py-2 font-medium text-slate-900 dark:text-slate-100">
                      {row.studentName}
                    </td>
                    <td className="px-3 py-2 font-mono text-slate-700 dark:text-slate-300">
                      {row.phoneNumber}
                    </td>
                    <td className="px-3 py-2 text-slate-600 dark:text-slate-300">
                      {[row.course, row.university].filter(Boolean).join(" / ") || "—"}
                    </td>
                    <td className="px-3 py-2">
                      <StatusBadge variant={statusToVariant(row.status)}>
                        {row.status === "valid"
                          ? "Valid"
                          : row.status === "warning"
                            ? "Duplicate"
                            : "Rejected"}
                      </StatusBadge>
                    </td>
                    <td className="px-3 py-2 text-slate-600 dark:text-slate-300">
                      {row.issues.length > 0 ? row.issues.join("; ") : "Ready to import"}
                    </td>
                    <td className="px-3 py-2 text-right">
                      <button
                        type="button"
                        onClick={() => startEditRow(row.rowNumber)}
                        className="inline-flex items-center gap-1 rounded border border-slate-200 px-2 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
                      >
                        <Edit3 className="h-3 w-3" /> Edit
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="flex justify-end">
            <button
              type="button"
              disabled={submitting || (dataMode !== "backend" && importableRows.length === 0)}
              onClick={async () => {
                setSubmitting(true);
                try {
                  const uploadFile =
                    rowsEdited && preview.headers.length > 0
                      ? buildCsvFileFromRows(preview.headers, preview.rows, preview.fileName)
                      : selectedFile;
                  await onConfirmRows(
                    importableRows,
                    preview.fileName,
                    uploadFile,
                    columnMapping,
                    targetAgentKey,
                    updateExisting
                  );
                } finally {
                  setSubmitting(false);
                }
              }}
              className="rounded-lg bg-[#1764B1] px-4 py-2 text-xs font-semibold text-white hover:bg-[#124B87] disabled:cursor-not-allowed disabled:opacity-50 dark:bg-sky-600 dark:hover:bg-sky-500"
            >
              {submitting
                ? "Importing..."
                : `${submitLabel} (${importableRows.length})`}
            </button>
          </div>
        </>
      )}
    </div>
  );
}
