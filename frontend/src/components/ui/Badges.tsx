"use client";

import React from "react";

export type BadgeVariant = "blue" | "green" | "yellow" | "red" | "gray";

const VARIANT_CLASSES: Record<BadgeVariant, string> = {
  blue: "bg-[#eaf2ff] text-[#1764B1] border-[#bfdbfe] dark:bg-sky-950/60 dark:text-sky-300 dark:border-sky-800",
  green: "bg-emerald-50 text-emerald-700 border-emerald-200 dark:bg-emerald-950/60 dark:text-emerald-300 dark:border-emerald-800",
  yellow: "bg-amber-50 text-amber-800 border-amber-200 dark:bg-amber-950/60 dark:text-amber-300 dark:border-amber-800",
  red: "bg-rose-50 text-rose-700 border-rose-200 dark:bg-rose-950/60 dark:text-rose-300 dark:border-rose-800",
  gray: "bg-slate-100 text-slate-700 border-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700",
};

export function StatusBadge({
  children,
  variant = "gray",
}: {
  children: React.ReactNode;
  variant?: BadgeVariant;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${VARIANT_CLASSES[variant]}`}
    >
      {children}
    </span>
  );
}

export function statusToVariant(status: string): BadgeVariant {
  const lower = status.toLowerCase();
  if (
    [
      "active",
      "completed",
      "completed_verified",
      "published",
      "running",
      "valid",
    ].includes(lower)
  ) {
    return "green";
  }
  if (
    [
      "paused",
      "scheduled",
      "pending",
      "draft",
      "callback_scheduled",
      "warning",
      "interrupted",
    ].includes(lower)
  ) {
    return "yellow";
  }
  if (["failed", "stopped", "wrong_person", "error", "no_answer"].includes(lower)) {
    return "red";
  }
  if (["called", "archived"].includes(lower)) {
    return "blue";
  }
  return "gray";
}

export function formatStatusLabel(status: string): string {
  return status
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}
