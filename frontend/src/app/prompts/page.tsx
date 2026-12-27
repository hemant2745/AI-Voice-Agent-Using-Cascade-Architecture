"use client";

import React, { Suspense, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Eye, FileCode2, History, RotateCcw, Save, UploadCloud } from "lucide-react";
import { usePlatform } from "@/context/PlatformContext";
import { formatIstTimestamp } from "@/services/platformService";
import { StatusBadge, statusToVariant } from "@/components/ui/Badges";

function PromptManagementContent() {
  const searchParams = useSearchParams();
  const initialAgentParam = searchParams.get("agent") ?? "all";

  const {
    agents,
    prompts,
    savePromptDraft,
    publishPromptVersion,
    restorePromptVersion,
    loading,
  } = usePlatform();

  const [agentFilter, setAgentFilter] = useState(initialAgentParam);
  const [selectedId, setSelectedId] = useState<string>("");
  const [editorText, setEditorText] = useState("");
  const [changeNote, setChangeNote] = useState("");
  const [previewMode, setPreviewMode] = useState(false);

  const visiblePrompts = useMemo(
    () =>
      prompts.filter((p) => agentFilter === "all" || p.agentId === agentFilter),
    [prompts, agentFilter]
  );

  const activePrompt = useMemo(() => {
    const found = visiblePrompts.find((p) => p.id === selectedId);
    return found ?? visiblePrompts[0] ?? prompts[0] ?? null;
  }, [visiblePrompts, selectedId, prompts]);

  useEffect(() => {
    if (activePrompt) {
      setEditorText(activePrompt.content);
    }
  }, [activePrompt]);

  if (loading || !activePrompt) {
    return (
      <div className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white" />
    );
  }

  return (
    <div className="space-y-6">
      {/* Header & Agent Selector */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Prompt Management &amp; Version History (Demo)
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Edit drafts, publish demo versions, and test rollbacks locally. Repository production `.txt` prompt files are never modified.
          </p>
        </div>
        <select
          aria-label="Select agent filter"
          value={agentFilter}
          onChange={(e) => {
            setAgentFilter(e.target.value);
            setSelectedId("");
          }}
          className="rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium text-slate-800"
        >
          <option value="all">All Production Agents</option>
          {agents.map((a) => (
            <option key={a.id} value={a.id}>
              {a.displayName}
            </option>
          ))}
        </select>
      </div>

      {/* Main Split View */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Prompt List */}
        <div className="space-y-2 lg:col-span-4">
          {visiblePrompts.map((p) => {
            const active = p.id === activePrompt.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => {
                  setSelectedId(p.id);
                  setEditorText(p.content);
                  setChangeNote("");
                }}
                className={`w-full rounded-xl border p-4 text-left transition-colors ${
                  active
                    ? "border-[#0056d2] bg-[#eaf2ff]"
                    : "border-slate-200 bg-white hover:bg-slate-50"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="text-sm font-semibold text-slate-900">{p.name}</div>
                  <StatusBadge variant={statusToVariant(p.status)}>
                    {p.status}
                  </StatusBadge>
                </div>
                <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-600">
                  <span>{p.agentName}</span>
                  <span>•</span>
                  <span className="rounded bg-white px-1.5 py-0.5 text-[11px] font-medium">
                    {p.category}
                  </span>
                </div>
                <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500">
                  <span>Version: {p.version}</span>
                  <span>{formatIstTimestamp(p.lastUpdated)}</span>
                </div>
              </button>
            );
          })}
        </div>

        {/* Right: Editor & Versions */}
        <div className="space-y-5 lg:col-span-8">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <FileCode2 className="h-4 w-4 text-[#0056d2]" />
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    {activePrompt.name}
                  </h3>
                  <div className="text-xs text-slate-500">
                    {activePrompt.agentName} • Current: {activePrompt.version} ({activePrompt.category})
                  </div>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setPreviewMode((m) => !m)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Eye className="h-3.5 w-3.5" />
                {previewMode ? "Back to Editor" : "Prompt Preview"}
              </button>
            </div>

            {previewMode ? (
              <div className="rounded-xl border border-slate-200 bg-[#f4f7fc] p-4 text-xs">
                <div className="mb-2 font-semibold text-[#0056d2]">
                  Rendered Prompt Preview (Mock Sample Injection)
                </div>
                <pre className="whitespace-pre-wrap font-sans leading-relaxed text-slate-800">
                  {editorText.replace(/\[Student Name\]|\{student_name\}|\{full_name\}/g, "Aarav Sharma")}
                </pre>
              </div>
            ) : (
              <textarea
                rows={12}
                aria-label="Prompt editor"
                value={editorText}
                onChange={(e) => setEditorText(e.target.value)}
                className="w-full rounded-xl border border-slate-200 bg-white p-3.5 font-mono text-xs leading-relaxed text-slate-800 focus:border-[#0056d2] focus:outline-none"
              />
            )}

            <div className="mt-4 flex flex-wrap items-center gap-3">
              <input
                type="text"
                placeholder="Optional change note (e.g., Improved Hinglish greeting)..."
                value={changeNote}
                onChange={(e) => setChangeNote(e.target.value)}
                className="min-w-[220px] flex-1 rounded-lg border border-slate-200 px-3 py-2 text-xs text-slate-800"
              />
              <button
                type="button"
                onClick={() => savePromptDraft(activePrompt.id, editorText, changeNote)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                <Save className="h-3.5 w-3.5" />
                Save Draft
              </button>
              <button
                type="button"
                onClick={() =>
                  publishPromptVersion(activePrompt.id, editorText, changeNote)
                }
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#0056d2] px-4 py-2 text-xs font-semibold text-white hover:bg-[#003e9c]"
              >
                <UploadCloud className="h-3.5 w-3.5" />
                Publish Demo Version
              </button>
            </div>
          </div>

          {/* Audit / Version History */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="mb-3 flex items-center gap-2">
              <History className="h-4 w-4 text-[#0056d2]" />
              <h4 className="text-sm font-semibold text-slate-900">
                Version History &amp; Rollback (Demo)
              </h4>
            </div>
            <div className="divide-y divide-slate-100 text-xs">
              {activePrompt.versions.map((ver) => (
                <div
                  key={ver.version}
                  className="flex flex-wrap items-center justify-between gap-2 py-3"
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono font-semibold text-slate-900">
                        {ver.version}
                      </span>
                      <StatusBadge variant={statusToVariant(ver.status)}>
                        {ver.status}
                      </StatusBadge>
                      <span className="text-slate-500">by {ver.updatedBy}</span>
                    </div>
                    <p className="mt-1 text-slate-600">{ver.changeNote}</p>
                    <p className="text-[11px] text-slate-400">
                      {formatIstTimestamp(ver.updatedAt)}
                    </p>
                  </div>
                  {ver.version !== activePrompt.version && (
                    <button
                      type="button"
                      onClick={() =>
                        restorePromptVersion(activePrompt.id, ver.version)
                      }
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      Restore Version
                    </button>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function PromptsPage() {
  return (
    <Suspense
      fallback={
        <div className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white" />
      }
    >
      <PromptManagementContent />
    </Suspense>
  );
}
