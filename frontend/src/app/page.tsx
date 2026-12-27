"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import {
  Activity,
  Bot,
  Calendar,
  CheckCircle2,
  Clock,
  IndianRupee,
  PhoneCall,
  PhoneOff,
  PhoneOutgoing,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { usePlatform } from "@/context/PlatformContext";
import {
  formatDuration,
  formatInr,
  formatIstTimestamp,
} from "@/services/platformService";
import {
  formatUsageCostCell,
  getCostStatusBadgeMeta,
} from "@/lib/billingDisplay";
import {
  StatusBadge,
  formatStatusLabel,
  statusToVariant,
} from "@/components/ui/Badges";
import type { DateRangePreset } from "@/types/platform";

const PRESET_OPTIONS: { id: DateRangePreset; label: string }[] = [
  { id: "today", label: "Today" },
  { id: "7d", label: "Last 7 Days" },
  { id: "30d", label: "Last 30 Days" },
  { id: "custom", label: "Custom Range" },
];

const PIE_COLORS = ["#0056d2", "#2563eb", "#0ea5e9", "#64748b"];

export default function DashboardPage() {
  const {
    loading,
    dataMode,
    agents,
    campaigns,
    callHistory,
    billingSummary,
    usageRecords,
    datePreset,
    setDatePreset,
  } = usePlatform();

  const [customFrom, setCustomFrom] = useState("2026-12-15");
  const [customTo, setCustomTo] = useState("2026-12-26");

  const isDemo = dataMode === "demo";
  const scaleFactor =
    !isDemo
      ? 1
      : datePreset === "today"
        ? 0.16
        : datePreset === "7d"
          ? 0.48
          : datePreset === "custom"
            ? 0.72
            : 1;

  const kpis = useMemo(() => {
    const completed = campaigns.reduce((sum, c) => sum + c.completedCalls, 0);
    const failed = campaigns.reduce((sum, c) => sum + c.failedCalls, 0);
    const pending = campaigns.reduce((sum, c) => sum + c.pendingCalls, 0);
    const baseTotal = completed + failed;

    if (!isDemo) {
      const persistedDurationSec = callHistory.reduce(
        (sum, c) => sum + (c.durationSeconds || 0),
        0
      );
      return {
        totalCalls: callHistory.length || baseTotal,
        successfulCalls: completed,
        failedCalls: failed,
        pendingCalls: pending,
        totalDurationFormatted: `${Math.round(persistedDurationSec / 60).toLocaleString("en-IN")} mins`,
        estimatedTotalCost: billingSummary?.estimatedBreakdown.totalEstimatedCostInr ?? 0,
      };
    }

    const totalCalls = Math.max(1, Math.round(baseTotal * scaleFactor));
    const successfulCalls = Math.max(1, Math.round(completed * scaleFactor));
    const failedCalls = Math.max(0, Math.round(failed * scaleFactor));
    const pendingCalls = Math.max(0, Math.round(pending * (datePreset === "today" ? 0.5 : 1)));
    const totalDurationSec = totalCalls * 162;

    return {
      totalCalls,
      successfulCalls,
      failedCalls,
      pendingCalls,
      totalDurationFormatted: `${Math.round(totalDurationSec / 60).toLocaleString("en-IN")} mins`,
      estimatedTotalCost: billingSummary?.estimatedBreakdown.totalEstimatedCostInr ?? 0,
    };
  }, [campaigns, callHistory, isDemo, scaleFactor, datePreset, billingSummary]);

  const agentDistribution = useMemo(
    () =>
      agents.map((a) => ({
        name: a.displayName.replace("Sara — ", ""),
        calls: Math.max(1, Math.round(a.totalCalls * scaleFactor)),
      })),
    [agents, scaleFactor]
  );

  const providerExpenditure = useMemo(() => {
    const map = new Map<string, number>();
    for (const row of usageRecords) {
      if (row.costStatus === "unknown" || row.estimatedCostInr === null) {
        continue;
      }
      map.set(
        row.providerName,
        Number(((map.get(row.providerName) ?? 0) + row.estimatedCostInr * scaleFactor).toFixed(2))
      );
    }
    return Array.from(map.entries()).map(([provider, costInr]) => ({
      provider,
      costInr,
    }));
  }, [usageRecords, scaleFactor]);

  if (loading) {
    return (
      <div className="space-y-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-6">
          {Array.from({ length: 6 }).map((_, idx) => (
            <div
              key={idx}
              className="h-28 animate-pulse rounded-xl border border-slate-200 bg-white"
            />
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header Controls & Date Filter */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Voice Operations Overview (Demo Metrics)
          </h2>
          <p className="text-xs text-slate-500">
            Simulated metrics illustrating College Vidya multi-agent calling performance and estimated INR spend.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {PRESET_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setDatePreset(opt.id)}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                datePreset === opt.id
                  ? "bg-[#0056d2] text-white"
                  : "border border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
              }`}
            >
              {opt.label}
            </button>
          ))}
          {datePreset === "custom" && (
            <div className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs">
              <Calendar className="h-3.5 w-3.5 text-slate-500" />
              <input
                type="date"
                aria-label="Custom range start date"
                value={customFrom}
                onChange={(e) => setCustomFrom(e.target.value)}
                className="bg-transparent text-xs text-slate-700 focus:outline-none"
              />
              <span className="text-slate-400">to</span>
              <input
                type="date"
                aria-label="Custom range end date"
                value={customTo}
                onChange={(e) => setCustomTo(e.target.value)}
                className="bg-transparent text-xs text-slate-700 focus:outline-none"
              />
            </div>
          )}
        </div>
      </div>

      {/* KPI Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
        {[
          {
            label: "Total Calls (Demo)",
            value: kpis.totalCalls.toLocaleString("en-IN"),
            icon: PhoneCall,
            accent: "text-[#0056d2] bg-[#eaf2ff]",
          },
          {
            label: "Successful Calls",
            value: kpis.successfulCalls.toLocaleString("en-IN"),
            icon: CheckCircle2,
            accent: "text-emerald-700 bg-emerald-50",
          },
          {
            label: "Failed Calls",
            value: kpis.failedCalls.toLocaleString("en-IN"),
            icon: PhoneOff,
            accent: "text-rose-700 bg-rose-50",
          },
          {
            label: "Pending Calls",
            value: kpis.pendingCalls.toLocaleString("en-IN"),
            icon: PhoneOutgoing,
            accent: "text-amber-700 bg-amber-50",
          },
          {
            label: "Total Call Duration",
            value: kpis.totalDurationFormatted,
            icon: Clock,
            accent: "text-sky-700 bg-sky-50",
          },
          {
            label:
              (billingSummary?.unpricedUsageCount ?? 0) > 0
                ? "Calculated Cost (Partial)"
                : "Estimated Total Cost",
            value: formatInr(kpis.estimatedTotalCost),
            subtext:
              (billingSummary?.unpricedUsageCount ?? 0) > 0
                ? `Excludes ${billingSummary?.unpricedUsageCount} unpriced record(s)`
                : undefined,
            icon: IndianRupee,
            accent: "text-[#0056d2] bg-[#eaf2ff]",
          },
        ].map((card) => {
          const Icon = card.icon;
          return (
            <div
              key={card.label}
              className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-slate-500">{card.label}</span>
                <span className={`rounded-lg p-1.5 ${card.accent}`}>
                  <Icon className="h-4 w-4" />
                </span>
              </div>
              <div className="mt-3 text-xl font-bold text-slate-900">{card.value}</div>
              {"subtext" in card && card.subtext && (
                <div className="mt-1 text-[11px] font-medium text-amber-700">{card.subtext}</div>
              )}
            </div>
          );
        })}
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Calls Over Time (Simulated)
              </h3>
              <p className="text-xs text-slate-500">
                Total daily outbound attempts across active campaigns
              </p>
            </div>
            <StatusBadge variant="blue">Demo Trend</StatusBadge>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={billingSummary?.dailySeries ?? []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis tick={{ fontSize: 11, fill: "#64748b" }} />
                <Tooltip />
                <Area
                  type="monotone"
                  dataKey="callsCount"
                  name="Total Calls"
                  stroke="#0056d2"
                  fill="#eaf2ff"
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Successful vs Failed Calls (Simulated)
              </h3>
              <p className="text-xs text-slate-500">
                Daily completed outcomes versus failed/unanswered calls
              </p>
            </div>
            <StatusBadge variant="green">Outcome Split</StatusBadge>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={billingSummary?.dailySeries ?? []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis tick={{ fontSize: 11, fill: "#64748b" }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="successfulCalls" name="Successful" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="failedCalls" name="Failed" fill="#ef4444" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Agent-Wise Call Distribution
              </h3>
              <p className="text-xs text-slate-500">
                Share across the four production College Vidya voice agents
              </p>
            </div>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={agentDistribution}
                  dataKey="calls"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={52}
                  outerRadius={86}
                  paddingAngle={3}
                >
                  {agentDistribution.map((entry, index) => (
                    <Cell key={entry.name} fill={PIE_COLORS[index % PIE_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Estimated Provider-Wise Expenditure (INR)
              </h3>
              <p className="text-xs text-slate-500">
                Simulated cost breakdown across LLM, STT, TTS &amp; Telephony
              </p>
            </div>
            <Link href="/billing" className="text-xs font-medium text-[#0056d2] hover:underline">
              Open Billing
            </Link>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={providerExpenditure} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis
                  dataKey="provider"
                  type="category"
                  width={130}
                  tick={{ fontSize: 11, fill: "#334155" }}
                />
                <Tooltip />
                <Bar dataKey="costInr" name="Est. Spend (₹)" fill="#0056d2" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Bottom Tables: Recent Campaigns & Recent Calls */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Recent Calling Campaigns</h3>
            <Link href="/campaigns" className="text-xs font-medium text-[#0056d2] hover:underline">
              View all
            </Link>
          </div>
          <div className="space-y-3">
            {campaigns.slice(0, 4).map((c) => (
              <div
                key={c.id}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-100 bg-[#f4f7fc] p-3"
              >
                <div className="min-w-0">
                  <div className="truncate text-sm font-medium text-slate-900">{c.name}</div>
                  <div className="mt-0.5 text-xs text-slate-500">
                    {c.agentName} • {c.completedCalls}/{c.totalStudents} completed
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <StatusBadge variant={statusToVariant(c.status)}>
                    {formatStatusLabel(c.status)}
                  </StatusBadge>
                  <span className="text-xs font-semibold text-slate-700">
                    {formatInr(c.estimatedExpenditureInr)}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Recent Calls (Sample)</h3>
            <Link href="/calls" className="text-xs font-medium text-[#0056d2] hover:underline">
              Full Call History
            </Link>
          </div>
          <div className="space-y-3">
            {callHistory.slice(0, 4).map((call) => (
              <div
                key={call.callId}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-100 bg-[#f4f7fc] p-3"
              >
                <div className="min-w-0">
                  <div className="text-sm font-medium text-slate-900">
                    {call.studentName}{" "}
                    <span className="text-xs font-normal text-slate-500">
                      ({call.maskedPhone})
                    </span>
                  </div>
                  <div className="mt-0.5 text-xs text-slate-500">
                    {call.agentName} • {formatDuration(call.durationSeconds)} •{" "}
                    {formatIstTimestamp(call.startTime)}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <StatusBadge variant={statusToVariant(call.status)}>
                    {formatStatusLabel(call.status)}
                  </StatusBadge>
                  <span className="text-xs font-semibold text-slate-700">
                    {formatInr(call.estimatedCostInr)}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Agent Activity & Provider Usage Summary */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Bot className="h-4 w-4 text-[#0056d2]" />
              <h3 className="text-sm font-semibold text-slate-900">
                Production Agent Activity
              </h3>
            </div>
            <Link href="/agents" className="text-xs font-medium text-[#0056d2] hover:underline">
              Configure Agents
            </Link>
          </div>
          <div className="divide-y divide-slate-100 text-xs">
            {agents.map((agent) => (
              <div key={agent.id} className="flex items-center justify-between py-2.5">
                <div>
                  <div className="font-semibold text-slate-900">{agent.displayName}</div>
                  <div className="text-slate-500">
                    {agent.llmModel} • {agent.voiceName}
                  </div>
                </div>
                <div className="text-right">
                  <div className="font-semibold text-slate-900">
                    {agent.totalCalls} calls
                  </div>
                  <div className="text-emerald-700">{agent.successRatePercent}% success</div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-[#0056d2]" />
              <h3 className="text-sm font-semibold text-slate-900">
                Provider Usage Summary (Estimated INR)
              </h3>
            </div>
            <Link href="/providers" className="text-xs font-medium text-[#0056d2] hover:underline">
              Manage Providers
            </Link>
          </div>
          <div className="divide-y divide-slate-100 text-xs">
            {usageRecords.slice(0, 5).map((rec) => {
              const badge = getCostStatusBadgeMeta(rec.costStatus);
              const scaledCost =
                rec.costStatus === "unknown" || rec.estimatedCostInr === null
                  ? null
                  : rec.estimatedCostInr * scaleFactor;
              return (
                <div key={rec.id} className="flex items-center justify-between gap-2 py-2.5">
                  <div>
                    <div className="font-semibold text-slate-900">
                      {rec.providerName}{" "}
                      <span className="font-normal text-slate-500">({rec.serviceType})</span>
                    </div>
                    <div className="text-slate-500">
                      {rec.usageQuantity.toLocaleString("en-IN")} {rec.usageUnit}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <StatusBadge variant={badge.variant}>{badge.label}</StatusBadge>
                    <span className="font-semibold text-slate-900">
                      {formatUsageCostCell(rec.costStatus, scaledCost)}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
