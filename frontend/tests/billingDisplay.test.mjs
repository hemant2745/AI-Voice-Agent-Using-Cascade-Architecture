import assert from "node:assert/strict";
import test from "node:test";
import {
  formatUsageCostCell,
  getBudgetReliabilityState,
  getCostStatusBadgeMeta,
} from "../src/lib/billingDisplay.ts";

test("billingDisplay distinguishes unknown, known_zero, and calculated usage costs", () => {
  assert.equal(formatUsageCostCell("unknown", null), "Unknown / Unpriced");
  assert.equal(formatUsageCostCell("unknown", 0), "Unknown / Unpriced");
  assert.equal(getCostStatusBadgeMeta("unknown").label, "Unknown (Unpriced)");

  const freeCell = formatUsageCostCell("known_zero", 0);
  assert.ok(freeCell.includes("Verified"));
  assert.equal(getCostStatusBadgeMeta("known_zero").label, "Known Zero (₹0)");

  const calcCell = formatUsageCostCell("calculated", 12.5);
  assert.ok(calcCell.includes("12.5"));
  assert.equal(getCostStatusBadgeMeta("calculated").label, "Calculated");
});

test("getBudgetReliabilityState discloses partial budget when unpriced records exist", () => {
  const baseSummary = {
    isSimulated: true,
    currency: "INR",
    unpricedUsageCount: 3,
    remainingBudgetIsReliable: false,
    budgetReliabilityNote: null,
    budget: {
      allocatedBudgetInr: 25000,
      estimatedSpentInr: 100,
      invoicedSpentInr: null,
      remainingBudgetInr: 24900,
      utilizationPercent: 0.4,
    },
    estimatedBreakdown: {
      llmCostInr: 100,
      sttCostInr: 0,
      ttsCostInr: 0,
      telephonyCostInr: 0,
      totalEstimatedCostInr: 100,
    },
    efficiencyMetrics: {
      costPerCallInr: 0,
      costPerMinuteInr: 0,
      totalBillableMinutes: 0,
      totalSimulatedCalls: 0,
    },
    dailySeries: [],
    providerBalances: [],
  };

  const unreliable = getBudgetReliabilityState(baseSummary);
  assert.equal(unreliable.isReliable, false);
  assert.equal(unreliable.unpricedCount, 3);
  assert.ok(unreliable.disclosure && unreliable.disclosure.includes("3 unpriced"));

  const reliable = getBudgetReliabilityState({
    ...baseSummary,
    unpricedUsageCount: 0,
    remainingBudgetIsReliable: true,
  });
  assert.equal(reliable.isReliable, true);
  assert.equal(reliable.unpricedCount, 0);
  assert.equal(reliable.disclosure, null);
});
