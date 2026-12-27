"use client";

import React, { useEffect, useState } from "react";
import { AlertTriangle, Save, Server, Shield } from "lucide-react";
import { usePlatform } from "@/context/PlatformContext";
import { StatusBadge } from "@/components/ui/Badges";

export default function PlatformSettingsPage() {
  const { settings, providerProfiles, updatePlatformSettings, loading } = usePlatform();

  const [defaultLlmProfileId, setDefaultLlmProfileId] = useState("");
  const [defaultSttProfileId, setDefaultSttProfileId] = useState("");
  const [defaultTtsProfileId, setDefaultTtsProfileId] = useState("");
  const [defaultLanguage, setDefaultLanguage] = useState("");
  const [defaultTimezone, setDefaultTimezone] = useState("");
  const [defaultMaxAttempts, setDefaultMaxAttempts] = useState(3);
  const [defaultRetryIntervalMinutes, setDefaultRetryIntervalMinutes] = useState(60);
  const [callingWindowStart, setCallingWindowStart] = useState("09:30");
  const [callingWindowEnd, setCallingWindowEnd] = useState("20:00");

  useEffect(() => {
    if (!settings) return;
    setDefaultLlmProfileId(settings.defaultLlmProfileId);
    setDefaultSttProfileId(settings.defaultSttProfileId);
    setDefaultTtsProfileId(settings.defaultTtsProfileId);
    setDefaultLanguage(settings.defaultLanguage);
    setDefaultTimezone(settings.defaultTimezone);
    setDefaultMaxAttempts(settings.defaultMaxAttempts);
    setDefaultRetryIntervalMinutes(settings.defaultRetryIntervalMinutes);
    setCallingWindowStart(settings.callingWindowStart);
    setCallingWindowEnd(settings.callingWindowEnd);
  }, [settings]);

  if (loading || !settings) {
    return (
      <div className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white" />
    );
  }

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    updatePlatformSettings({
      defaultLlmProfileId,
      defaultSttProfileId,
      defaultTtsProfileId,
      defaultLanguage,
      defaultTimezone,
      defaultMaxAttempts,
      defaultRetryIntervalMinutes,
      callingWindowStart,
      callingWindowEnd,
    });
  };

  return (
    <form onSubmit={handleSave} className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-base font-semibold text-slate-900">
              Platform Settings
            </h2>
            <StatusBadge variant="yellow">Demo Mode Active</StatusBadge>
          </div>
          <p className="mt-0.5 text-xs text-slate-500">
            Configure global UI defaults. Updating global profiles applies only to newly created campaigns and never overwrites existing campaign snapshots.
          </p>
        </div>
        <button
          type="submit"
          className="inline-flex items-center gap-1.5 rounded-lg bg-[#0056d2] px-4 py-2 text-xs font-semibold text-white hover:bg-[#003e9c]"
        >
          <Save className="h-3.5 w-3.5" />
          Save Demo Settings
        </button>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* General & Locale Preferences */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4 text-xs">
          <div className="flex items-center gap-2">
            <Shield className="h-4 w-4 text-[#0056d2]" />
            <h3 className="text-sm font-semibold text-slate-900">
              General Platform Preferences
            </h3>
          </div>
          <label className="block">
            <span className="font-medium text-slate-700">Organization</span>
            <input
              type="text"
              readOnly
              value={settings.organization}
              className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-slate-600"
            />
          </label>
          <label className="block">
            <span className="font-medium text-slate-700">Default Voice Language</span>
            <select
              value={defaultLanguage}
              onChange={(e) => setDefaultLanguage(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
            >
              <option value="auto (Hindi / Hinglish / English)">
                Auto (Hindi / Hinglish / English)
              </option>
              <option value="hi-IN">Hindi (hi-IN)</option>
              <option value="en-IN">Indian English (en-IN)</option>
            </select>
          </label>
          <label className="block">
            <span className="font-medium text-slate-700">Default Timezone</span>
            <select
              value={defaultTimezone}
              onChange={(e) => setDefaultTimezone(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
            >
              <option value="Asia/Kolkata (IST, UTC+05:30)">
                Asia/Kolkata (IST, UTC+05:30)
              </option>
            </select>
          </label>
        </section>

        {/* Default Provider Profiles */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4 text-xs">
          <h3 className="text-sm font-semibold text-slate-900">
            Default Provider Profiles (New Campaigns)
          </h3>
          <label className="block">
            <span className="font-medium text-slate-700">Default LLM Profile</span>
            <select
              value={defaultLlmProfileId}
              onChange={(e) => setDefaultLlmProfileId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
            >
              {providerProfiles
                .filter((p) => p.category === "llm")
                .map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.profileName}
                  </option>
                ))}
            </select>
          </label>
          <label className="block">
            <span className="font-medium text-slate-700">Default STT Profile</span>
            <select
              value={defaultSttProfileId}
              onChange={(e) => setDefaultSttProfileId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
            >
              {providerProfiles
                .filter((p) => p.category === "stt")
                .map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.profileName}
                  </option>
                ))}
            </select>
          </label>
          <label className="block">
            <span className="font-medium text-slate-700">Default TTS Profile</span>
            <select
              value={defaultTtsProfileId}
              onChange={(e) => setDefaultTtsProfileId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
            >
              {providerProfiles
                .filter((p) => p.category === "tts")
                .map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.profileName}
                  </option>
                ))}
            </select>
          </label>
        </section>

        {/* Default Campaign Settings */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4 text-xs">
          <h3 className="text-sm font-semibold text-slate-900">
            Default Campaign Policies
          </h3>
          <div className="grid grid-cols-2 gap-3">
            <label className="block">
              <span className="font-medium text-slate-700">Max Attempts / Lead</span>
              <input
                type="number"
                min={1}
                max={10}
                value={defaultMaxAttempts}
                onChange={(e) => setDefaultMaxAttempts(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
              />
            </label>
            <label className="block">
              <span className="font-medium text-slate-700">Retry Backoff (Minutes)</span>
              <input
                type="number"
                min={5}
                max={1440}
                value={defaultRetryIntervalMinutes}
                onChange={(e) => setDefaultRetryIntervalMinutes(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
              />
            </label>
            <label className="block">
              <span className="font-medium text-slate-700">Calling Window Start (IST)</span>
              <input
                type="time"
                value={callingWindowStart}
                onChange={(e) => setCallingWindowStart(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
              />
            </label>
            <label className="block">
              <span className="font-medium text-slate-700">Calling Window End (IST)</span>
              <input
                type="time"
                value={callingWindowEnd}
                onChange={(e) => setCallingWindowEnd(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
              />
            </label>
          </div>
        </section>

        {/* Future Concurrency Section */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3 text-xs">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Server className="h-4 w-4 text-[#0056d2]" />
              <h3 className="text-sm font-semibold text-slate-900">
                Concurrency &amp; Worker Pool Limits
              </h3>
            </div>
            <StatusBadge variant="gray">Not Configured</StatusBadge>
          </div>
          <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-amber-800">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div>
              <strong>Pending Backend Implementation:</strong> {settings.concurrencyNote}
            </div>
          </div>
          <div className="rounded-lg bg-[#f4f7fc] p-3 text-slate-600">
            Concurrent active call cap: <strong>Unassigned (requires Phase 3+ benchmarking)</strong>
          </div>
        </section>
      </div>
    </form>
  );
}
