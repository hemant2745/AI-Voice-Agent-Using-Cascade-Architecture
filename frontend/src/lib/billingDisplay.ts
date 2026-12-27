import type { BillingSummary, UsageCostStatus } from "@/types/platform";

export function formatInrAmount(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 2,
  }).format(value);
}

export function getCostStatusBadgeMeta(status: UsageCostStatus): {
  label: string;
  variant: "green" | "blue" | "yellow";
} {
  if (status === "calculated") {
    return { label: "Calculated", variant: "green" };
  }
  if (status === "known_zero") {
    return { label: "Known Zero (₹0)", variant: "blue" };
  }
  return { label: "Unknown (Unpriced)", variant: "yellow" };
}

export function formatUsageCostCell(
  costStatus: UsageCostStatus,
  estimatedCostInr: number | null | undefined
): string {
  if (costStatus === "unknown" || estimatedCostInr === null || estimatedCostInr === undefined) {
    return "Unknown / Unpriced";
  }
  if (costStatus === "known_zero") {
    return `${formatInrAmount(0)} (Verified ₹0)`;
  }
  return formatInrAmount(estimatedCostInr);
}

export function getBudgetReliabilityState(summary: BillingSummary): {
  unpricedCount: number;
  isReliable: boolean;
  disclosure: string | null;
} {
  const unpricedCount = Math.max(0, Number(summary.unpricedUsageCount ?? 0));
  const isReliable =
    unpricedCount === 0 && (summary.remainingBudgetIsReliable ?? true);
  if (isReliable) {
    return { unpricedCount: 0, isReliable: true, disclosure: null };
  }
  return {
    unpricedCount,
    isReliable: false,
    disclosure:
      summary.budgetReliabilityNote ||
      `Partial estimate: ${unpricedCount} unpriced usage record(s) have unknown cost and are excluded from expenditure totals; remaining allocated budget may be overstated.`,
  };
}
