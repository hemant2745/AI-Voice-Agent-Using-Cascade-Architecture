"use client";

import React from "react";
import { AlertCircle, IndianRupee, Wallet } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { usePlatform } from "@/context/PlatformContext";
import { formatInr } from "@/services/platformService";
import {
  formatUsageCostCell,
  getBudgetReliabilityState,
  getCostStatusBadgeMeta,
} from "@/lib/billingDisplay";
import { StatusBadge } from "@/components/ui/Badges";

export default function BillingPage() {
  const { billingSummary, usageRecords, datePreset, setDatePreset, loading } =
    usePlatform();

  if (loading || !billingSummary) {
    return (
      <div className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white" />
    );
  }

  const { budget, estimatedBreakdown, efficiencyMetrics, dailySeries, providerBalances } =
    billingSummary;
  const reliability = getBudgetReliabilityState(billingSummary);
  const unpricedByService = billingSummary.unpricedByServiceType ?? {};

  const providerChartData = [
    { name: "LLM", costInr: estimatedBreakdown.llmCostInr },
    { name: "STT", costInr: estimatedBreakdown.sttCostInr },
    { name: "TTS", costInr: estimatedBreakdown.ttsCostInr },
    { name: "Telephony", costInr: estimatedBreakdown.telephonyCostInr },
  ];

  return (
    <div className="space-y-6">
      {/* Top Clarity Notice */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-base font-semibold text-slate-900">
              INR Usage, Budget &amp; Provider Expenditure (Simulated)
            </h2>
            <StatusBadge variant="yellow">Simulated Billing Figures</StatusBadge>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Strictly separates <strong>Allocated Platform Budget</strong>,{" "}
            <strong>Estimated Expenditure</strong>, <strong>Invoiced Spend</strong>, and{" "}
            <strong>Actual Provider Wallet Balances</strong>.
          </p>
        </div>
        <div className="flex gap-2">
          {(["today", "7d", "30d"] as const).map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => setDatePreset(p)}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium ${
                datePreset === p
                  ? "bg-[#0056d2] text-white"
                  : "border border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
              }`}
            >
              {p === "today" ? "Today" : p === "7d" ? "Last 7 Days" : "Last 30 Days"}
            </button>
          ))}
        </div>
      </div>

      {/* Section A: Platform Budget */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-900">
            A. Platform Budget (INR — Simulated Ledger)
          </h3>
          <div className="flex flex-wrap items-center gap-2">
            {reliability.unpricedCount > 0 && (
              <StatusBadge variant="yellow">
                {reliability.unpricedCount} Unpriced Usage Record(s)
              </StatusBadge>
            )}
            <StatusBadge variant="blue">
              {budget.utilizationPercent}% Utilized
            </StatusBadge>
          </div>
        </div>
        {!reliability.isReliable && reliability.disclosure && (
          <div className="mb-4 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
            <div>
              <span className="font-semibold">Remaining budget is a partial estimate:</span>{" "}
              {reliability.disclosure}
            </div>
          </div>
        )}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <div className="rounded-xl border border-slate-100 bg-[#f4f7fc] p-4">
            <div className="text-xs text-slate-500">Allocated Budget</div>
            <div className="mt-1 text-xl font-bold text-slate-900">
              {formatInr(budget.allocatedBudgetInr)}
            </div>
          </div>
          <div className="rounded-xl border border-slate-100 bg-[#f4f7fc] p-4">
            <div className="text-xs text-slate-500">
              {reliability.isReliable ? "Estimated Amount Spent" : "Calculated Spend (Partial)"}
            </div>
            <div className="mt-1 text-xl font-bold text-[#0056d2]">
              {formatInr(budget.estimatedSpentInr)}
            </div>
          </div>
          <div className="rounded-xl border border-slate-100 bg-[#f4f7fc] p-4">
            <div className="text-xs text-slate-500">
              Remaining Allocated Budget
            </div>
            <div
              className={`mt-1 text-xl font-bold ${
                reliability.isReliable ? "text-emerald-700" : "text-amber-700"
              }`}
            >
              {formatInr(budget.remainingBudgetInr)}
            </div>
            {!reliability.isReliable && (
              <div className="mt-1 text-[11px] font-medium text-amber-700">
                Excludes unknown costs
              </div>
            )}
          </div>
          <div className="rounded-xl border border-slate-100 bg-[#f4f7fc] p-4">
            <div className="text-xs text-slate-500">Unpriced Usage Records</div>
            <div className="mt-1 text-xl font-bold text-slate-900">
              {reliability.unpricedCount}
            </div>
          </div>
          <div className="rounded-xl border border-slate-100 bg-[#f4f7fc] p-4">
            <div className="text-xs text-slate-500">Actual Invoiced Spend</div>
            <div className="mt-1 text-sm font-semibold text-slate-600">
              Not Connected (Pending Invoices)
            </div>
          </div>
        </div>
        <div className="mt-4">
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
            <div
              className="h-full rounded-full bg-[#0056d2]"
              style={{ width: `${Math.min(100, budget.utilizationPercent)}%` }}
            />
          </div>
        </div>
      </section>

      {/* Section B: Estimated Provider Expenditure */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <h3 className="mb-4 text-sm font-semibold text-slate-900">
          B. Estimated Provider Expenditure (Demo)
        </h3>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          {[
            { label: "Estimated LLM Cost", value: estimatedBreakdown.llmCostInr, unpriced: unpricedByService.llm ?? 0 },
            { label: "Estimated STT Cost", value: estimatedBreakdown.sttCostInr, unpriced: unpricedByService.stt ?? 0 },
            { label: "Estimated TTS Cost", value: estimatedBreakdown.ttsCostInr, unpriced: unpricedByService.tts ?? 0 },
            { label: "Estimated Telephony Cost", value: estimatedBreakdown.telephonyCostInr, unpriced: unpricedByService.telephony ?? 0 },
            {
              label: "Total Calculated Cost",
              value: estimatedBreakdown.totalEstimatedCostInr,
              unpriced: reliability.unpricedCount,
              highlight: true,
            },
          ].map((item) => (
            <div
              key={item.label}
              className={`rounded-xl border p-4 ${
                item.highlight
                  ? "border-[#bfdbfe] bg-[#eaf2ff]"
                  : "border-slate-200 bg-white"
              }`}
            >
              <div className="text-xs text-slate-600">{item.label}</div>
              <div className="mt-1.5 flex items-center gap-1 text-lg font-bold text-slate-900">
                <IndianRupee className="h-4 w-4 text-[#0056d2]" />
                {formatInr(item.value).replace("₹", "")}
              </div>
              {item.unpriced > 0 && (
                <div className="mt-1 text-[11px] font-medium text-amber-700">
                  +{item.unpriced} unpriced record(s)
                </div>
              )}
            </div>
          ))}
        </div>
      </section>

      {/* Section D: Cost Analytics */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs xl:col-span-2">
          <h3 className="mb-4 text-sm font-semibold text-slate-900">
            D. Daily Estimated Expenditure (INR)
          </h3>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={dailySeries}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis tick={{ fontSize: 11, fill: "#64748b" }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="llmInr" stackId="a" name="LLM (₹)" fill="#0056d2" />
                <Bar dataKey="sttInr" stackId="a" name="STT (₹)" fill="#0ea5e9" />
                <Bar dataKey="ttsInr" stackId="a" name="TTS (₹)" fill="#6366f1" />
                <Bar
                  dataKey="telephonyInr"
                  stackId="a"
                  name="Telephony (₹)"
                  fill="#94a3b8"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div>
            <h3 className="mb-4 text-sm font-semibold text-slate-900">
              Unit Economics &amp; Category Split
            </h3>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-lg bg-[#f4f7fc] p-3">
                <div className="text-slate-500">Est. Cost / Call</div>
                <div className="mt-1 text-lg font-bold text-slate-900">
                  {formatInr(efficiencyMetrics.costPerCallInr)}
                </div>
              </div>
              <div className="rounded-lg bg-[#f4f7fc] p-3">
                <div className="text-slate-500">Est. Cost / Minute</div>
                <div className="mt-1 text-lg font-bold text-slate-900">
                  {formatInr(efficiencyMetrics.costPerMinuteInr)}
                </div>
              </div>
            </div>
          </div>

          <div className="mt-4 h-44 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={providerChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis tick={{ fontSize: 11, fill: "#64748b" }} />
                <Tooltip />
                <Bar dataKey="costInr" name="Estimated Cost (₹)" fill="#0056d2" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Section C: Provider-wise Usage Table */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <h3 className="mb-4 text-sm font-semibold text-slate-900">
          C. Provider-Wise Usage Ledger (Simulated)
        </h3>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50 text-left font-semibold text-slate-600">
              <tr>
                <th className="px-4 py-2.5">Provider</th>
                <th className="px-4 py-2.5">Service Type</th>
                <th className="px-4 py-2.5">Model / Voice</th>
                <th className="px-4 py-2.5">Usage Quantity</th>
                <th className="px-4 py-2.5">Cost Status</th>
                <th className="px-4 py-2.5">Period</th>
                <th className="px-4 py-2.5 text-right">Estimated Expenditure (INR)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {usageRecords.map((row) => {
                const badge = getCostStatusBadgeMeta(row.costStatus);
                return (
                  <tr key={row.id} className="hover:bg-slate-50">
                    <td className="px-4 py-3 font-semibold text-slate-900">
                      {row.providerName}
                    </td>
                    <td className="px-4 py-3">
                      <StatusBadge variant="blue">{row.serviceType}</StatusBadge>
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-600">
                      {row.modelOrVoice}
                    </td>
                    <td className="px-4 py-3 text-slate-700">
                      {row.usageQuantity.toLocaleString("en-IN")} {row.usageUnit}
                    </td>
                    <td className="px-4 py-3">
                      <StatusBadge variant={badge.variant}>{badge.label}</StatusBadge>
                    </td>
                    <td className="px-4 py-3 text-slate-500">{row.usagePeriod}</td>
                    <td className="px-4 py-3 text-right font-semibold text-slate-900">
                      {formatUsageCostCell(row.costStatus, row.estimatedCostInr)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Section E: Actual Provider Wallet Balance */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="mb-3 flex items-center gap-2">
          <Wallet className="h-4 w-4 text-[#0056d2]" />
          <h3 className="text-sm font-semibold text-slate-900">
            E. Actual Provider Wallet Balances
          </h3>
        </div>
        <div className="mb-4 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>
            Live provider wallet balances are intentionally marked <strong>Unavailable / Not Connected</strong> in Demo Mode. No fabricated wallet balances are shown; not every third-party provider offers a balance-polling API.
          </span>
        </div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
          {providerBalances.map((bal) => (
            <div
              key={bal.providerKey}
              className="rounded-xl border border-slate-200 bg-[#f4f7fc] p-4 text-xs"
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-900">{bal.providerName}</span>
                <StatusBadge variant="gray">
                  {bal.connectionStatus === "not_connected"
                    ? "Not Connected"
                    : "Unavailable (Demo)"}
                </StatusBadge>
              </div>
              <div className="mt-2 text-sm font-semibold text-slate-500">
                Wallet Balance: Unavailable
              </div>
              <p className="mt-1 text-[11px] text-slate-500">{bal.note}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
