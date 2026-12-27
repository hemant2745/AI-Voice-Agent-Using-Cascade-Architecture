"use client";

import React, { useState } from "react";
import Link from "next/link";
import {
  Bot,
  CheckCircle2,
  Cpu,
  Eye,
  FileCode2,
  Mic,
  Settings2,
  ShieldCheck,
  Volume2,
} from "lucide-react";
import { usePlatform } from "@/context/PlatformContext";
import { formatIstTimestamp } from "@/services/platformService";
import { StatusBadge, statusToVariant } from "@/components/ui/Badges";
import { Modal } from "@/components/ui/Modal";
import type { Agent } from "@/types/platform";

export default function AgentsPage() {
  const { agents, agentSchemas, prompts, updateAgentConfig, loading } = usePlatform();
  const [selectedAgent, setSelectedAgent] = useState<Agent | null>(null);
  const [editingAgent, setEditingAgent] = useState<Agent | null>(null);

  const [formLlm, setFormLlm] = useState("");
  const [formStt, setFormStt] = useState("");
  const [formTts, setFormTts] = useState("");
  const [formVoice, setFormVoice] = useState("");
  const [formPace, setFormPace] = useState("1.0");
  const [formStatus, setFormStatus] = useState<"active" | "paused">("active");

  const openEditModal = (agent: Agent) => {
    setEditingAgent(agent);
    setFormLlm(`${agent.llmProvider} :: ${agent.llmModel}`);
    setFormStt(`${agent.sttProvider} :: ${agent.sttModel}`);
    setFormTts(`${agent.ttsProvider} :: ${agent.ttsModel}`);
    setFormVoice(agent.voiceName);
    setFormPace(String(agent.ttsPace));
    setFormStatus(agent.status);
  };

  const handleSaveEdit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!editingAgent) return;
    const [llmProvider, llmModel] = formLlm.split(" :: ");
    const [sttProvider, sttModel] = formStt.split(" :: ");
    const [ttsProvider, ttsModel] = formTts.split(" :: ");
    updateAgentConfig(editingAgent.id, {
      llmProvider: llmProvider?.trim() || editingAgent.llmProvider,
      llmModel: llmModel?.trim() || editingAgent.llmModel,
      sttProvider: sttProvider?.trim() || editingAgent.sttProvider,
      sttModel: sttModel?.trim() || editingAgent.sttModel,
      ttsProvider: ttsProvider?.trim() || editingAgent.ttsProvider,
      ttsModel: ttsModel?.trim() || editingAgent.ttsModel,
      voiceName: formVoice.trim() || editingAgent.voiceName,
      ttsPace: Number(formPace) || editingAgent.ttsPace,
      status: formStatus,
    });
    setEditingAgent(null);
  };

  const activePromptForSelected = selectedAgent
    ? prompts.find((p) => p.id === selectedAgent.promptId)
    : null;

  if (loading) {
    return (
      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        {Array.from({ length: 4 }).map((_, idx) => (
          <div key={idx} className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white" />
        ))}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Production Voice Agents ({agents.length})
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Loaded dynamically via the mock agent catalog service (test folder &amp; template agents excluded). Editing values here updates local demo state only and never modifies repository JSON files.
          </p>
        </div>
        <StatusBadge variant="blue">Cascade Engine Integrated Schema</StatusBadge>
      </div>

      {/* Agent Cards */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        {agents.map((agent) => (
          <div
            key={agent.id}
            className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-xs transition-shadow hover:shadow-sm"
          >
            <div>
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="flex items-start gap-3">
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#eaf2ff] text-[#0056d2]">
                    <Bot className="h-5 w-5" />
                  </div>
                  <div>
                    <h3 className="text-base font-semibold text-slate-900">
                      {agent.displayName}
                    </h3>
                    <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                      <span className="font-mono">{agent.id}</span>
                      <span>•</span>
                      <span>{agent.modeLabel}</span>
                    </div>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <StatusBadge variant={agent.agentType === "specialized" ? "blue" : "gray"}>
                    {agent.agentType === "specialized" ? "Specialized" : "Generic Adapter"}
                  </StatusBadge>
                  <StatusBadge variant={statusToVariant(agent.status)}>
                    {agent.status === "active" ? "Active" : "Paused"}
                  </StatusBadge>
                </div>
              </div>

              <p className="mt-3 text-xs leading-relaxed text-slate-600">
                {agent.description}
              </p>

              {/* Provider & Voice Badges */}
              <div className="mt-4 grid grid-cols-2 gap-3 rounded-xl border border-slate-100 bg-[#f4f7fc] p-3 text-xs sm:grid-cols-4">
                <div>
                  <div className="flex items-center gap-1 text-slate-500">
                    <Cpu className="h-3.5 w-3.5" /> LLM
                  </div>
                  <div className="mt-0.5 font-semibold text-slate-900">{agent.llmModel}</div>
                </div>
                <div>
                  <div className="flex items-center gap-1 text-slate-500">
                    <Mic className="h-3.5 w-3.5" /> STT
                  </div>
                  <div className="mt-0.5 font-semibold text-slate-900">{agent.sttModel}</div>
                </div>
                <div>
                  <div className="flex items-center gap-1 text-slate-500">
                    <Volume2 className="h-3.5 w-3.5" /> TTS
                  </div>
                  <div className="mt-0.5 font-semibold text-slate-900">{agent.ttsModel}</div>
                </div>
                <div>
                  <div className="text-slate-500">Voice</div>
                  <div className="mt-0.5 truncate font-semibold text-slate-900">
                    {agent.voiceName}
                  </div>
                </div>
              </div>

              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                <span>
                  Total Calls (Demo):{" "}
                  <strong className="text-slate-800">{agent.totalCalls}</strong>
                </span>
                <span>
                  Last Activity:{" "}
                  <strong className="text-slate-700">
                    {formatIstTimestamp(agent.lastActivityAt)}
                  </strong>
                </span>
              </div>
            </div>

            {/* Card Actions */}
            <div className="mt-5 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-4">
              <Link
                href={`/playground?agent=${encodeURIComponent(agent.id)}`}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#0056d2] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#003e9c]"
              >
                <Mic className="h-3.5 w-3.5" />
                Test Agent
              </Link>
              <button
                type="button"
                onClick={() => setSelectedAgent(agent)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#0056d2]/30 bg-[#0056d2]/5 px-3.5 py-2 text-xs font-semibold text-[#0056d2] hover:bg-[#0056d2]/10"
              >
                <Eye className="h-3.5 w-3.5" />
                View Details
              </button>
              <button
                type="button"
                onClick={() => openEditModal(agent)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Settings2 className="h-3.5 w-3.5" />
                Edit Configuration
              </button>
              <Link
                href={`/prompts?agent=${agent.id}`}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <FileCode2 className="h-3.5 w-3.5" />
                Manage Prompt
              </Link>
            </div>
          </div>
        ))}
      </div>

      {/* Agent Details Modal */}
      <Modal
        open={Boolean(selectedAgent)}
        onClose={() => setSelectedAgent(null)}
        title={selectedAgent?.displayName ?? "Agent Details"}
        subtitle={selectedAgent ? `ID: ${selectedAgent.id} • Adapter: ${selectedAgent.adapterName}` : undefined}
        maxWidthClass="max-w-3xl"
      >
        {selectedAgent && (
          <div className="space-y-5 text-xs">
            {/* 1. General Information */}
            <section className="rounded-xl border border-slate-200 p-4">
              <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-[#0056d2]">
                1. General Information
              </h4>
              <p className="text-slate-700">{selectedAgent.description}</p>
              <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-3">
                <div>
                  <span className="text-slate-500">Agent ID:</span>{" "}
                  <span className="font-mono font-medium">{selectedAgent.id}</span>
                </div>
                <div>
                  <span className="text-slate-500">Aliases:</span>{" "}
                  <span className="font-medium">{selectedAgent.aliases.join(", ")}</span>
                </div>
                <div>
                  <span className="text-slate-500">Summary Schema:</span>{" "}
                  <span className="font-medium">
                    {selectedAgent.summarySupported
                      ? selectedAgent.summarySchema
                      : "Not configured"}
                  </span>
                </div>
              </div>
              <div className="mt-3 rounded-lg bg-[#f4f7fc] p-2.5 text-slate-700">
                <strong>Opening Message:</strong> {selectedAgent.openingMessage}
              </div>
            </section>

            {/* 2. Provider Configuration & 3. Voice Configuration */}
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <section className="rounded-xl border border-slate-200 p-4">
                <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-[#0056d2]">
                  2. Provider Configuration
                </h4>
                <dl className="space-y-1.5 text-slate-700">
                  <div className="flex justify-between">
                    <dt className="text-slate-500">LLM:</dt>
                    <dd className="font-medium">
                      {selectedAgent.llmProvider} ({selectedAgent.llmModel})
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-500">STT:</dt>
                    <dd className="font-medium">
                      {selectedAgent.sttProvider} ({selectedAgent.sttModel})
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-500">TTS:</dt>
                    <dd className="font-medium">
                      {selectedAgent.ttsProvider} ({selectedAgent.ttsModel})
                    </dd>
                  </div>
                </dl>
              </section>

              <section className="rounded-xl border border-slate-200 p-4">
                <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-[#0056d2]">
                  3. Voice Configuration
                </h4>
                <dl className="space-y-1.5 text-slate-700">
                  <div className="flex justify-between">
                    <dt className="text-slate-500">Speaker / Voice:</dt>
                    <dd className="font-mono font-medium">{selectedAgent.voiceName}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-500">Speaking Pace:</dt>
                    <dd className="font-medium">{selectedAgent.ttsPace}x</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-500">Language Mode:</dt>
                    <dd className="font-medium">{selectedAgent.languageMode}</dd>
                  </div>
                </dl>
              </section>
            </div>

            {/* 4. Agent Prompt & Workflow + Security Gates */}
            <section className="rounded-xl border border-slate-200 p-4">
              <div className="mb-2 flex items-center justify-between">
                <h4 className="text-xs font-semibold uppercase tracking-wide text-[#0056d2]">
                  4. Agent Prompt ({selectedAgent.promptVersion})
                </h4>
                <span className="font-mono text-[11px] text-slate-500">
                  {selectedAgent.promptSource}
                </span>
              </div>
              <pre className="max-h-40 overflow-y-auto whitespace-pre-wrap rounded-lg bg-slate-50 p-3 font-mono text-[11px] text-slate-700">
                {activePromptForSelected?.content ?? "Mock prompt preview unavailable."}
              </pre>
              <div className="mt-3">
                <div className="mb-1.5 flex items-center gap-1.5 font-semibold text-slate-800">
                  <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
                  Python Security Gates Preserved
                </div>
                <ul className="space-y-1 text-slate-600">
                  {selectedAgent.securityGates.map((gate) => (
                    <li key={gate} className="flex items-start gap-1.5">
                      <CheckCircle2 className="mt-0.5 h-3 w-3 shrink-0 text-emerald-600" />
                      <span>{gate}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </section>

            {/* 5. Required Student Fields */}
            <section className="rounded-xl border border-slate-200 p-4">
              <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-[#0056d2]">
                5. Required &amp; Optional Student Fields
              </h4>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                {(agentSchemas[selectedAgent.id]?.fields ?? [
                  ...selectedAgent.requiredStudentFields.map((f) => ({
                    key: f.key,
                    label: f.label,
                    required: true,
                    help_text: f.description,
                    field_type: "text",
                  })),
                  ...selectedAgent.optionalStudentFields.map((f) => ({
                    key: f.key,
                    label: f.label,
                    required: false,
                    help_text: f.description,
                    field_type: "text",
                  })),
                ]).map((f) => (
                  <div
                    key={f.key}
                    className="rounded-lg border border-slate-100 bg-slate-50 p-2.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-slate-900">{f.label}</span>
                      <StatusBadge variant={f.required ? "blue" : "gray"}>
                        {f.required ? "Required" : "Optional"}
                      </StatusBadge>
                    </div>
                    <p className="mt-1 text-[11px] text-slate-500">
                      {f.help_text || `Field type: ${f.field_type}`}
                    </p>
                  </div>
                ))}
              </div>
            </section>

            {/* 6. Performance Overview */}
            <section className="rounded-xl border border-slate-200 bg-[#f4f7fc] p-4">
              <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-[#0056d2]">
                6. Performance Overview (Simulated Demo Data)
              </h4>
              <div className="grid grid-cols-3 gap-4 text-center">
                <div className="rounded-lg bg-white p-3">
                  <div className="text-slate-500">Total Calls</div>
                  <div className="mt-1 text-base font-bold text-slate-900">
                    {selectedAgent.totalCalls}
                  </div>
                </div>
                <div className="rounded-lg bg-white p-3">
                  <div className="text-slate-500">Success Rate</div>
                  <div className="mt-1 text-base font-bold text-emerald-700">
                    {selectedAgent.successRatePercent}%
                  </div>
                </div>
                <div className="rounded-lg bg-white p-3">
                  <div className="text-slate-500">Avg Duration</div>
                  <div className="mt-1 text-base font-bold text-slate-900">
                    {selectedAgent.avgDurationSeconds}s
                  </div>
                </div>
              </div>
            </section>

            <div className="flex justify-end gap-2 border-t border-slate-100 pt-3">
              <Link
                href={`/playground?agent=${encodeURIComponent(selectedAgent.id)}`}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#0056d2] px-4 py-2 text-xs font-semibold text-white hover:bg-[#003e9c]"
              >
                <Mic className="h-3.5 w-3.5" />
                Launch Browser Test in Playground
              </Link>
            </div>
          </div>
        )}
      </Modal>

      {/* Edit Configuration Modal */}
      <Modal
        open={Boolean(editingAgent)}
        onClose={() => setEditingAgent(null)}
        title={`Edit Demo Config — ${editingAgent?.displayName ?? ""}`}
        subtitle="Changes apply locally in Demo Mode state only; repo files remain unchanged."
        maxWidthClass="max-w-lg"
      >
        {editingAgent && (
          <form onSubmit={handleSaveEdit} className="space-y-4 text-xs">
            <label className="block">
              <span className="font-medium text-slate-700">LLM Provider &amp; Model</span>
              <select
                value={formLlm}
                onChange={(e) => setFormLlm(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-slate-800"
              >
                <option value="Google Gemini :: gemini-3.5-flash-lite">
                  Google Gemini :: gemini-3.5-flash-lite
                </option>
                <option value="OpenAI :: gpt-4o-mini">OpenAI :: gpt-4o-mini</option>
                <option value="Anthropic :: claude-3-5-haiku-latest">
                  Anthropic :: claude-3-5-haiku-latest
                </option>
                <option value="Groq :: llama-3.3-70b-versatile">
                  Groq :: llama-3.3-70b-versatile
                </option>
                <option value="Gnani (Evon 3.5) :: evon-v3.5">
                  Gnani (Evon 3.5) :: evon-v3.5
                </option>
              </select>
            </label>

            <label className="block">
              <span className="font-medium text-slate-700">STT Provider &amp; Model</span>
              <select
                value={formStt}
                onChange={(e) => setFormStt(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-slate-800"
              >
                <option value="Sarvam AI :: saaras:v4">Sarvam AI :: saaras:v4</option>
                <option value="Gnani Prisma STT :: prisma-v3.0">
                  Gnani Prisma STT :: prisma-v3.0
                </option>
              </select>
            </label>

            <label className="block">
              <span className="font-medium text-slate-700">TTS Provider &amp; Model</span>
              <select
                value={formTts}
                onChange={(e) => setFormTts(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-slate-800"
              >
                <option value="Sarvam AI :: bulbul:v4-flash">
                  Sarvam AI :: bulbul:v4-flash
                </option>
                <option value="Gnani Timbre TTS :: timbre-v3.0">
                  Gnani Timbre TTS :: timbre-v3.0
                </option>
              </select>
            </label>

            <div className="grid grid-cols-2 gap-3">
              <label className="block">
                <span className="font-medium text-slate-700">Voice Name</span>
                <input
                  type="text"
                  required
                  value={formVoice}
                  onChange={(e) => setFormVoice(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-slate-800"
                />
              </label>
              <label className="block">
                <span className="font-medium text-slate-700">TTS Pace (0.5 - 2.0)</span>
                <input
                  type="number"
                  step="0.01"
                  min="0.5"
                  max="2.0"
                  required
                  value={formPace}
                  onChange={(e) => setFormPace(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-slate-800"
                />
              </label>
            </div>

            <label className="block">
              <span className="font-medium text-slate-700">Agent Status</span>
              <select
                value={formStatus}
                onChange={(e) => setFormStatus(e.target.value as "active" | "paused")}
                className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-slate-800"
              >
                <option value="active">Active</option>
                <option value="paused">Paused</option>
              </select>
            </label>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setEditingAgent(null)}
                className="rounded-lg border border-slate-200 px-4 py-2 font-medium text-slate-700 hover:bg-slate-50"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="rounded-lg bg-[#0056d2] px-4 py-2 font-semibold text-white hover:bg-[#003e9c]"
              >
                Save Demo Changes
              </button>
            </div>
          </form>
        )}
      </Modal>
    </div>
  );
}
