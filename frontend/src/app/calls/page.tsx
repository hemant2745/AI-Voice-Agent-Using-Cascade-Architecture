"use client";

import React, { useMemo, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Clock,
  FileText,
  IndianRupee,
  Search,
  ShieldAlert,
  ShieldCheck,
  X,
} from "lucide-react";
import { usePlatform } from "@/context/PlatformContext";
import {
  formatDuration,
  formatInr,
  formatIstTimestamp,
} from "@/services/platformService";
import {
  StatusBadge,
  formatStatusLabel,
  statusToVariant,
} from "@/components/ui/Badges";
import type { CallRecord } from "@/types/platform";

const PAGE_SIZE = 5;

export default function CallHistoryPage() {
  const { callHistory, agents, campaigns, loading } = usePlatform();
  const [search, setSearch] = useState("");
  const [agentFilter, setAgentFilter] = useState("all");
  const [campaignFilter, setCampaignFilter] = useState("all");
  const [statusFilter, setStatusFilter] = useState("all");
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");
  const [page, setPage] = useState(1);
  const [selectedCall, setSelectedCall] = useState<CallRecord | null>(null);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return callHistory.filter((c) => {
      if (agentFilter !== "all" && c.agentId !== agentFilter) return false;
      if (campaignFilter !== "all" && c.campaignId !== campaignFilter) return false;
      if (statusFilter !== "all" && c.status !== statusFilter) return false;
      if (dateFrom && c.startTime.slice(0, 10) < dateFrom) return false;
      if (dateTo && c.startTime.slice(0, 10) > dateTo) return false;
      if (!q) return true;
      return (
        c.callId.toLowerCase().includes(q) ||
        c.studentName.toLowerCase().includes(q) ||
        c.campaignName.toLowerCase().includes(q)
      );
    });
  }, [callHistory, search, agentFilter, campaignFilter, statusFilter, dateFrom, dateTo]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const currentPage = Math.min(page, totalPages);
  const pageRows = filtered.slice(
    (currentPage - 1) * PAGE_SIZE,
    currentPage * PAGE_SIZE
  );

  if (loading) {
    return (
      <div className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white" />
    );
  }

  return (
    <div className="space-y-6">
      {/* Filter Bar */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Call History &amp; Reports (Sample Demo Records)
            </h2>
            <p className="text-xs text-slate-500">
              Phone numbers are masked in listing views. Select any call row to view transcripts, AI summary, and provider usage.
            </p>
          </div>
          <StatusBadge variant="yellow">Demo Transcripts</StatusBadge>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-6">
          <div className="relative md:col-span-2">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              type="text"
              placeholder="Search Call ID, student, campaign..."
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-lg border border-slate-200 py-2 pl-9 pr-3 text-xs text-slate-800 focus:border-[#0056d2] focus:outline-none"
            />
          </div>

          <select
            aria-label="Filter by agent"
            value={agentFilter}
            onChange={(e) => {
              setAgentFilter(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-200 px-2.5 py-2 text-xs text-slate-700"
          >
            <option value="all">All Agents</option>
            {agents.map((a) => (
              <option key={a.id} value={a.id}>
                {a.displayName}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by campaign"
            value={campaignFilter}
            onChange={(e) => {
              setCampaignFilter(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-200 px-2.5 py-2 text-xs text-slate-700"
          >
            <option value="all">All Campaigns</option>
            {campaigns.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by call status"
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-200 px-2.5 py-2 text-xs text-slate-700"
          >
            <option value="all">All Statuses</option>
            <option value="completed_verified">Completed Verified</option>
            <option value="completed">Completed</option>
            <option value="wrong_person">Wrong Person</option>
            <option value="no_answer">No Answer</option>
            <option value="failed">Failed</option>
          </select>

          <div className="flex items-center gap-1.5">
            <input
              type="date"
              aria-label="Filter start date"
              value={dateFrom}
              onChange={(e) => {
                setDateFrom(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-lg border border-slate-200 px-2 py-2 text-xs text-slate-700"
            />
            <input
              type="date"
              aria-label="Filter end date"
              value={dateTo}
              onChange={(e) => {
                setDateTo(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-lg border border-slate-200 px-2 py-2 text-xs text-slate-700"
            />
          </div>
        </div>
      </div>

      {/* Table */}
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50 text-left font-semibold text-slate-600">
              <tr>
                <th className="px-4 py-3">Call ID</th>
                <th className="px-4 py-3">Student</th>
                <th className="px-4 py-3">Phone (Masked)</th>
                <th className="px-4 py-3">Agent</th>
                <th className="px-4 py-3">Campaign</th>
                <th className="px-4 py-3">Start Time</th>
                <th className="px-4 py-3">Duration</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3 text-right">Est. Cost (INR)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {pageRows.length === 0 ? (
                <tr>
                  <td colSpan={9} className="px-4 py-8 text-center text-slate-500">
                    No call records match the current filters.
                  </td>
                </tr>
              ) : (
                pageRows.map((call) => (
                  <tr
                    key={call.callId}
                    onClick={() => setSelectedCall(call)}
                    className="cursor-pointer hover:bg-[#f4f7fc]"
                  >
                    <td className="px-4 py-3 font-mono font-semibold text-[#0056d2]">
                      {call.callId}
                    </td>
                    <td className="px-4 py-3 font-medium text-slate-900">
                      {call.studentName}
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-600">
                      {call.maskedPhone}
                    </td>
                    <td className="px-4 py-3 text-slate-700">{call.agentName}</td>
                    <td className="px-4 py-3 text-slate-600">{call.campaignName}</td>
                    <td className="px-4 py-3 text-slate-600">
                      {formatIstTimestamp(call.startTime)}
                    </td>
                    <td className="px-4 py-3 text-slate-700">
                      {formatDuration(call.durationSeconds)}
                    </td>
                    <td className="px-4 py-3">
                      <StatusBadge variant={statusToVariant(call.status)}>
                        {formatStatusLabel(call.status)}
                      </StatusBadge>
                    </td>
                    <td className="px-4 py-3 text-right font-semibold text-slate-900">
                      {formatInr(call.estimatedCostInr)}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="flex items-center justify-between border-t border-slate-200 px-4 py-3 text-xs text-slate-600">
          <span>
            Showing {pageRows.length} of {filtered.length} call(s)
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={currentPage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 hover:bg-slate-50 disabled:opacity-40"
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
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 hover:bg-slate-50 disabled:opacity-40"
            >
              Next <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Call Detail Slide-Over Drawer */}
      {selectedCall && (
        <div className="fixed inset-0 z-50 flex justify-end bg-slate-900/35">
          <div className="flex h-full w-full max-w-2xl flex-col bg-white shadow-2xl">
            <div className="flex items-start justify-between border-b border-slate-200 px-6 py-4">
              <div>
                <div className="flex items-center gap-2">
                  <h3 className="text-base font-semibold text-slate-900">
                    {selectedCall.callId}
                  </h3>
                  <StatusBadge variant={statusToVariant(selectedCall.status)}>
                    {formatStatusLabel(selectedCall.status)}
                  </StatusBadge>
                  <StatusBadge variant="yellow">Demo Record</StatusBadge>
                </div>
                <p className="mt-0.5 text-xs text-slate-500">
                  {selectedCall.studentName} ({selectedCall.maskedPhone}) •{" "}
                  {selectedCall.agentName}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setSelectedCall(null)}
                aria-label="Close call details drawer"
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="flex-1 space-y-5 overflow-y-auto p-6 text-xs">
              {/* Overview KPIs */}
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded-xl border border-slate-200 p-3">
                  <div className="flex items-center gap-1 text-slate-500">
                    <Clock className="h-3.5 w-3.5" /> Duration
                  </div>
                  <div className="mt-1 text-sm font-bold text-slate-900">
                    {formatDuration(selectedCall.durationSeconds)}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 p-3">
                  <div className="flex items-center gap-1 text-slate-500">
                    <IndianRupee className="h-3.5 w-3.5" /> Est. Cost
                  </div>
                  <div className="mt-1 text-sm font-bold text-[#0056d2]">
                    {formatInr(selectedCall.estimatedCostInr)}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 p-3">
                  <div className="text-slate-500">Identity Gate</div>
                  <div className="mt-1 flex items-center gap-1 font-semibold">
                    {selectedCall.identityVerified ? (
                      <span className="flex items-center gap-1 text-emerald-700">
                        <ShieldCheck className="h-3.5 w-3.5" /> Verified
                      </span>
                    ) : (
                      <span className="flex items-center gap-1 text-rose-700">
                        <ShieldAlert className="h-3.5 w-3.5" /> Unverified
                      </span>
                    )}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 p-3">
                  <div className="text-slate-500">Campaign</div>
                  <div className="mt-1 truncate font-semibold text-slate-800">
                    {selectedCall.campaignName}
                  </div>
                </div>
              </div>

              {/* AI Generated Summary */}
              <section className="rounded-xl border border-[#bfdbfe] bg-[#eaf2ff] p-4">
                <div className="mb-2 flex items-center gap-1.5 font-semibold text-[#003e9c]">
                  <FileText className="h-4 w-4" />
                  AI-Generated Post-Call Summary (Demo)
                </div>
                <p className="leading-relaxed text-slate-800">
                  {selectedCall.summary.overview}
                </p>
                <div className="mt-3 flex flex-wrap gap-2">
                  <StatusBadge variant="blue">
                    Outcome: {selectedCall.summary.outcome}
                  </StatusBadge>
                  <StatusBadge
                    variant={selectedCall.summary.followUpRequired ? "yellow" : "gray"}
                  >
                    {selectedCall.summary.followUpRequired
                      ? `Follow-up: ${selectedCall.summary.followUpDetails}`
                      : "No Follow-up Required"}
                  </StatusBadge>
                </div>
                <ul className="mt-3 list-disc space-y-1 pl-4 text-slate-700">
                  {selectedCall.summary.keyPoints.map((pt) => (
                    <li key={pt}>{pt}</li>
                  ))}
                </ul>
              </section>

              {/* Transcript */}
              <section className="rounded-xl border border-slate-200 p-4">
                <h4 className="mb-3 font-semibold text-slate-900">
                  Call Transcript (Sample Conversation)
                </h4>
                <div className="space-y-2.5">
                  {selectedCall.transcript.map((turn) => (
                    <div
                      key={turn.turn}
                      className={`rounded-xl p-3 ${
                        turn.speaker === "sara"
                          ? "border border-[#bfdbfe] bg-[#f4f7fc]"
                          : "border border-slate-200 bg-white"
                      }`}
                    >
                      <div className="mb-1 flex items-center justify-between text-[11px] text-slate-500">
                        <span className="font-semibold uppercase text-slate-800">
                          {turn.speaker === "sara" ? "Sara (AI Agent)" : "Student"}
                        </span>
                        <span className="flex items-center gap-2">
                          {turn.stage ? (
                            <span className="rounded bg-slate-200/70 px-1.5 py-0.5 font-mono text-[10px]">
                              {turn.stage}
                            </span>
                          ) : null}
                          <span>{turn.timestamp}</span>
                        </span>
                      </div>
                      <p className="text-slate-800">{turn.text}</p>
                    </div>
                  ))}
                </div>
              </section>

              {/* Provider Usage Breakdown */}
              <section className="rounded-xl border border-slate-200 p-4">
                <h4 className="mb-3 font-semibold text-slate-900">
                  Provider Usage &amp; Estimated Cost Breakdown
                </h4>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  <div className="rounded-lg bg-slate-50 p-3">
                    <div className="font-medium text-slate-700">
                      LLM: {selectedCall.providerUsage.llmProvider} (
                      {selectedCall.providerUsage.llmModel})
                    </div>
                    <div className="mt-1 text-slate-500">
                      In: {selectedCall.providerUsage.inputTokens} tok • Out:{" "}
                      {selectedCall.providerUsage.outputTokens} tok
                    </div>
                    <div className="mt-1 font-semibold text-slate-900">
                      {formatInr(selectedCall.providerUsage.llmCostInr)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <div className="font-medium text-slate-700">
                      STT: {selectedCall.providerUsage.sttProvider}
                    </div>
                    <div className="mt-1 text-slate-500">
                      Audio Duration: {selectedCall.providerUsage.sttSeconds}s
                    </div>
                    <div className="mt-1 font-semibold text-slate-900">
                      {formatInr(selectedCall.providerUsage.sttCostInr)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <div className="font-medium text-slate-700">
                      TTS: {selectedCall.providerUsage.ttsProvider}
                    </div>
                    <div className="mt-1 text-slate-500">
                      Billed Characters: {selectedCall.providerUsage.ttsBilledChars}
                    </div>
                    <div className="mt-1 font-semibold text-slate-900">
                      {formatInr(selectedCall.providerUsage.ttsCostInr)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <div className="font-medium text-slate-700">
                      Telephony: {selectedCall.providerUsage.telephonyProvider}
                    </div>
                    <div className="mt-1 text-slate-500">
                      Billable: {selectedCall.providerUsage.telephonyBillableMinutes} min
                    </div>
                    <div className="mt-1 font-semibold text-slate-900">
                      {formatInr(selectedCall.providerUsage.telephonyCostInr)}
                    </div>
                  </div>
                </div>
              </section>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
