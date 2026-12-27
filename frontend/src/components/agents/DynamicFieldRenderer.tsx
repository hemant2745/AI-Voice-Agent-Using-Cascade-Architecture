"use client";

import React, { useState } from "react";
import { AlertCircle, EyeOff, Lock, VolumeX } from "lucide-react";
import type { AgentStudentSchema, FieldSchema } from "@/types/platform";

interface DynamicFieldRendererProps {
  schema: AgentStudentSchema;
  values: Record<string, unknown>;
  onChange: (key: string, value: unknown) => void;
  fieldErrors?: Record<string, string>;
  highlightedKeys?: string[];
  onlyKeys?: string[];
}

function groupFields(fields: FieldSchema[]): Array<{ group: string; items: FieldSchema[] }> {
  const order: string[] = [];
  const buckets = new Map<string, FieldSchema[]>();
  for (const field of fields) {
    const grp = field.group || "Details";
    if (!buckets.has(grp)) {
      buckets.set(grp, []);
      order.push(grp);
    }
    buckets.get(grp)!.push(field);
  }
  return order.map((group) => ({ group, items: buckets.get(group)! }));
}

function SelectorWithCustom({
  field,
  value,
  onChange,
  hasError,
}: {
  field: FieldSchema;
  value: string;
  onChange: (v: string) => void;
  hasError: boolean;
}) {
  const inOptions = !value || field.options.includes(value);
  const [customMode, setCustomMode] = useState<boolean>(!inOptions && Boolean(value));

  return (
    <div className="space-y-1.5">
      {!customMode ? (
        <select
          value={value}
          onChange={(e) => {
            if (e.target.value === "__custom__") {
              setCustomMode(true);
              onChange("");
            } else {
              onChange(e.target.value);
            }
          }}
          className={`w-full rounded-lg border px-3 py-2 text-xs transition-colors focus:outline-none ${
            hasError
              ? "border-rose-500 bg-rose-50/40 text-slate-900 dark:border-rose-500 dark:bg-rose-950/30 dark:text-slate-100"
              : "border-slate-200 bg-white text-slate-900 focus:border-[#1764B1] dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:focus:border-sky-400"
          }`}
        >
          <option value="">
            {field.placeholder || `Select ${field.label}`}
          </option>
          {field.options.map((opt) => (
            <option key={opt} value={opt}>
              {opt}
            </option>
          ))}
          {field.allow_custom && (
            <option value="__custom__">+ Enter custom {field.label}...</option>
          )}
        </select>
      ) : (
        <div className="flex gap-1.5">
          <input
            type="text"
            value={value}
            placeholder={field.placeholder || `Enter ${field.label}`}
            onChange={(e) => onChange(e.target.value)}
            className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-[#1764B1] focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
          />
          <button
            type="button"
            onClick={() => setCustomMode(false)}
            className="shrink-0 rounded-lg border border-slate-200 px-2.5 py-1.5 text-[11px] font-medium text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            List
          </button>
        </div>
      )}
    </div>
  );
}

function MultiSelectField({
  field,
  value,
  onChange,
}: {
  field: FieldSchema;
  value: string[];
  onChange: (next: string[]) => void;
}) {
  const [customTag, setCustomTag] = useState("");

  const toggleItem = (opt: string) => {
    if (value.includes(opt)) {
      onChange(value.filter((item) => item !== opt));
    } else {
      onChange([...value, opt]);
    }
  };

  return (
    <div className="space-y-2 rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 dark:border-slate-700 dark:bg-slate-900/60">
      <div className="flex flex-wrap gap-1.5">
        {field.options.map((opt) => {
          const active = value.includes(opt);
          return (
            <button
              key={opt}
              type="button"
              onClick={() => toggleItem(opt)}
              className={`rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
                active
                  ? "border-[#1764B1] bg-[#1764B1] text-white dark:border-sky-500 dark:bg-sky-600"
                  : "border-slate-200 bg-white text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
              }`}
            >
              {opt}
            </button>
          );
        })}
      </div>
      {field.allow_custom && (
        <div className="flex gap-1.5">
          <input
            type="text"
            value={customTag}
            placeholder="Add custom document..."
            onChange={(e) => setCustomTag(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && customTag.trim()) {
                e.preventDefault();
                if (!value.includes(customTag.trim())) {
                  onChange([...value, customTag.trim()]);
                }
                setCustomTag("");
              }
            }}
            className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1 text-[11px] text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
          />
          <button
            type="button"
            onClick={() => {
              if (customTag.trim() && !value.includes(customTag.trim())) {
                onChange([...value, customTag.trim()]);
              }
              setCustomTag("");
            }}
            className="rounded-md bg-slate-200 px-2.5 py-1 text-[11px] font-semibold text-slate-800 hover:bg-slate-300 dark:bg-slate-700 dark:text-slate-200"
          >
            Add
          </button>
        </div>
      )}
    </div>
  );
}

export function DynamicFieldRenderer({
  schema,
  values,
  onChange,
  fieldErrors = {},
  highlightedKeys = [],
  onlyKeys,
}: DynamicFieldRendererProps) {
  const visibleFields = onlyKeys
    ? schema.fields.filter((f) => onlyKeys.includes(f.key))
    : schema.fields;
  const groups = groupFields(visibleFields);
  const highlightSet = new Set(highlightedKeys);

  return (
    <div className="space-y-4">
      {groups.map(({ group, items }) => (
        <div
          key={group}
          className="rounded-xl border border-slate-200 bg-slate-50/50 p-3.5 dark:border-slate-800 dark:bg-slate-900/40"
        >
          <div className="mb-3 flex items-center justify-between border-b border-slate-200/80 pb-2 dark:border-slate-800">
            <h4 className="text-[11px] font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-300">
              {group}
            </h4>
            <span className="text-[10px] font-medium text-slate-400">
              {items.filter((i) => i.required).length > 0
                ? `${items.filter((i) => i.required).length} required`
                : "Optional context"}
            </span>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {items.map((field) => {
              const rawVal = values[field.key];
              const strVal =
                rawVal === null || rawVal === undefined ? "" : String(rawVal);
              const errMsg = fieldErrors[field.key];
              const isHighlighted = highlightSet.has(field.key);
              const spanFull =
                field.field_type === "long_text" ||
                field.field_type === "multi_select" ||
                field.field_type === "url";

              return (
                <div
                  key={field.key}
                  className={`${spanFull ? "sm:col-span-2" : ""} ${
                    isHighlighted
                      ? "rounded-lg bg-amber-50/70 p-2 ring-1 ring-amber-300 dark:bg-amber-950/30 dark:ring-amber-700"
                      : ""
                  }`}
                >
                  <div className="mb-1 flex flex-wrap items-center justify-between gap-1">
                    <label className="text-xs font-medium text-slate-700 dark:text-slate-200">
                      {field.label}
                      {field.required && (
                        <span className="ml-0.5 font-bold text-rose-600 dark:text-rose-400">
                          *
                        </span>
                      )}
                    </label>
                    <div className="flex items-center gap-1">
                      {field.sensitive && (
                        <span
                          title="Protected student PII"
                          className="inline-flex items-center gap-0.5 rounded bg-slate-200/80 px-1.5 py-0.5 text-[10px] font-medium text-slate-600 dark:bg-slate-800 dark:text-slate-300"
                        >
                          <Lock className="h-2.5 w-2.5" /> PII
                        </span>
                      )}
                      {field.never_speak_tts && (
                        <span
                          title="Never spoken aloud by TTS"
                          className="inline-flex items-center gap-0.5 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 dark:bg-amber-900/50 dark:text-amber-300"
                        >
                          <VolumeX className="h-2.5 w-2.5" /> Never Spoken
                        </span>
                      )}
                      {field.key === "creator_club_eligible" && (
                        <span className="inline-flex items-center gap-0.5 rounded bg-blue-50 px-1.5 py-0.5 text-[10px] font-medium text-blue-700 dark:bg-blue-950/60 dark:text-sky-300">
                          <EyeOff className="h-2.5 w-2.5" /> Default Unknown
                        </span>
                      )}
                    </div>
                  </div>

                  {field.field_type === "boolean" ? (
                    field.nullable ? (
                      <select
                        value={
                          rawVal === true
                            ? "true"
                            : rawVal === false
                              ? "false"
                              : "null"
                        }
                        onChange={(e) => {
                          const v = e.target.value;
                          onChange(
                            field.key,
                            v === "true" ? true : v === "false" ? false : null
                          );
                        }}
                        className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-[#1764B1] focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                      >
                        <option value="null">Unknown / Not Specified (Default)</option>
                        <option value="true">Yes (True)</option>
                        <option value="false">No (False)</option>
                      </select>
                    ) : (
                      <label className="flex cursor-pointer items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200">
                        <input
                          type="checkbox"
                          checked={Boolean(rawVal)}
                          onChange={(e) => onChange(field.key, e.target.checked)}
                          className="h-4 w-4 rounded border-slate-300 text-[#1764B1] focus:ring-[#1764B1]"
                        />
                        <span>{Boolean(rawVal) ? "Yes (Confirmed)" : "No (Unverified / False)"}</span>
                      </label>
                    )
                  ) : field.field_type === "multi_select" ? (
                    <MultiSelectField
                      field={field}
                      value={Array.isArray(rawVal) ? rawVal.map(String) : []}
                      onChange={(next) => onChange(field.key, next)}
                    />
                  ) : field.field_type === "dropdown" ||
                    field.field_type === "university_selector" ||
                    field.field_type === "course_selector" ? (
                    <SelectorWithCustom
                      field={field}
                      value={strVal}
                      onChange={(next) => onChange(field.key, next)}
                      hasError={Boolean(errMsg) || isHighlighted}
                    />
                  ) : field.field_type === "long_text" ? (
                    <textarea
                      rows={2}
                      value={strVal}
                      placeholder={field.placeholder}
                      onChange={(e) => onChange(field.key, e.target.value)}
                      className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-[#1764B1] focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                    />
                  ) : (
                    <input
                      type={
                        field.field_type === "number"
                          ? "number"
                          : field.field_type === "email"
                            ? "email"
                            : field.field_type === "date"
                              ? "date"
                              : field.field_type === "url"
                                ? "url"
                                : "text"
                      }
                      step={field.field_type === "number" ? "0.5" : undefined}
                      min={field.field_type === "number" ? "0" : undefined}
                      max={field.field_type === "number" ? "70" : undefined}
                      value={strVal}
                      placeholder={field.placeholder}
                      onChange={(e) => {
                        if (field.field_type === "number") {
                          onChange(
                            field.key,
                            e.target.value === "" ? null : Number(e.target.value)
                          );
                        } else {
                          onChange(field.key, e.target.value);
                        }
                      }}
                      className={`w-full rounded-lg border px-3 py-2 text-xs transition-colors focus:outline-none ${
                        errMsg || isHighlighted
                          ? "border-rose-500 bg-rose-50/40 text-slate-900 dark:border-rose-500 dark:bg-rose-950/30 dark:text-slate-100"
                          : "border-slate-200 bg-white text-slate-900 focus:border-[#1764B1] dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:focus:border-sky-400"
                      }`}
                    />
                  )}

                  {field.help_text && (
                    <p className="mt-1 text-[10px] text-slate-500 dark:text-slate-400">
                      {field.help_text}
                    </p>
                  )}
                  {errMsg && (
                    <p className="mt-1 flex items-center gap-1 text-[11px] font-medium text-rose-600 dark:text-rose-400">
                      <AlertCircle className="h-3 w-3" /> {errMsg}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      ))}
    </div>
  );
}
