"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Hand,
  Loader2,
  Mic,
  MicOff,
  PhoneOff,
  Radio,
  RotateCcw,
  Sparkles,
  User,
  Volume2,
  Waves,
} from "lucide-react";
import { DynamicFieldRenderer } from "@/components/agents/DynamicFieldRenderer";
import { StatusBadge } from "@/components/ui/Badges";
import { usePlatform } from "@/context/PlatformContext";
import { FALLBACK_AGENT_SCHEMAS } from "@/data/agentSchemas";
import { PlaygroundVoiceClient } from "@/lib/browserAudio";
import {
  appendTranscriptTurn,
  buildInitialValuesForSchema,
  buildSampleValuesForSchema,
  mergeStudentValuesOnAgentSwitch,
  resolveAgentByQueryParam,
  validatePlaygroundStudentValues,
} from "@/lib/playgroundHelpers";
import { API_BASE_URL, API_CONFIGURED, ApiError } from "@/services/apiClient";
import { backendApi, formatDuration } from "@/services/platformService";
import type {
  Agent,
  AgentStudentSchema,
  PlaygroundAgentState,
  PlaygroundConnectionStatus,
  PlaygroundSessionResponse,
  PlaygroundTranscriptItem,
} from "@/types/platform";

const EMPTY_AGENT_LIST: Agent[] = [];

function connectionBadgeMeta(status: PlaygroundConnectionStatus): {
  label: string;
  variant: "gray" | "blue" | "green" | "yellow" | "red";
} {
  switch (status) {
    case "requesting_mic":
      return { label: "Requesting Mic", variant: "yellow" };
    case "connecting":
      return { label: "Connecting", variant: "blue" };
    case "connected":
      return { label: "Live Voice Connected", variant: "green" };
    case "ending":
      return { label: "Ending Session", variant: "yellow" };
    case "ended":
      return { label: "Session Ended", variant: "gray" };
    case "error":
      return { label: "Error", variant: "red" };
    default:
      return { label: "Ready", variant: "gray" };
  }
}

function agentStateMeta(state: PlaygroundAgentState): {
  label: string;
  variant: "gray" | "blue" | "green" | "yellow";
} {
  switch (state) {
    case "listening":
      return { label: "Listening", variant: "green" };
    case "speaking":
      return { label: "Agent Speaking", variant: "blue" };
    case "interrupted":
      return { label: "Interrupted", variant: "yellow" };
    default:
      return { label: "Idle", variant: "gray" };
  }
}

export function AgentPlaygroundClient() {
  const searchParams = useSearchParams();
  const requestedAgentParam = searchParams.get("agent");

  const {
    agents,
    agentSchemas,
    providerProfiles,
    prompts,
    settings,
    dataMode,
    loading,
  } = usePlatform();

  const availableAgents = useMemo(
    () => (agents.length > 0 ? agents : EMPTY_AGENT_LIST),
    [agents]
  );

  const [selectedAgentKey, setSelectedAgentKey] = useState<string>("");
  const [studentValues, setStudentValues] = useState<Record<string, unknown>>({});
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [formBannerError, setFormBannerError] = useState<string | null>(null);

  const [showOverrides, setShowOverrides] = useState(false);
  const [llmOverrideId, setLlmOverrideId] = useState<string>("");
  const [sttOverrideId, setSttOverrideId] = useState<string>("");
  const [ttsOverrideId, setTtsOverrideId] = useState<string>("");
  const [promptOverrideId, setPromptOverrideId] = useState<string>("");

  const [connectionStatus, setConnectionStatus] =
    useState<PlaygroundConnectionStatus>("idle");
  const [agentState, setAgentState] = useState<PlaygroundAgentState>("idle");
  const [muted, setMuted] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [endedNotice, setEndedNotice] = useState<string | null>(null);
  const [activeSession, setActiveSession] =
    useState<PlaygroundSessionResponse | null>(null);
  const [transcript, setTranscript] = useState<PlaygroundTranscriptItem[]>([]);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  const voiceClientRef = useRef<PlaygroundVoiceClient | null>(null);
  const activeSessionRef = useRef<PlaygroundSessionResponse | null>(null);
  const transcriptEndRef = useRef<HTMLDivElement | null>(null);
  const initializedQueryRef = useRef<string | null>(null);

  const activeSchema: AgentStudentSchema = useMemo(() => {
    const key = selectedAgentKey || "sara_post_admission";
    return (
      agentSchemas[key] ||
      FALLBACK_AGENT_SCHEMAS[key] ||
      FALLBACK_AGENT_SCHEMAS.sara_post_admission
    );
  }, [agentSchemas, selectedAgentKey]);

  const selectedAgent = useMemo(
    () => availableAgents.find((a) => a.id === selectedAgentKey) ?? availableAgents[0],
    [availableAgents, selectedAgentKey]
  );

  const llmProfiles = useMemo(
    () => providerProfiles.filter((p) => p.category === "llm" && p.status === "active"),
    [providerProfiles]
  );
  const sttProfiles = useMemo(
    () => providerProfiles.filter((p) => p.category === "stt" && p.status === "active"),
    [providerProfiles]
  );
  const ttsProfiles = useMemo(
    () => providerProfiles.filter((p) => p.category === "tts" && p.status === "active"),
    [providerProfiles]
  );
  const agentPrompts = useMemo(
    () => prompts.filter((p) => !selectedAgentKey || p.agentId === selectedAgentKey),
    [prompts, selectedAgentKey]
  );

  const isSessionBusy =
    connectionStatus === "requesting_mic" ||
    connectionStatus === "connecting" ||
    connectionStatus === "connected" ||
    connectionStatus === "ending";

  // Sync URL ?agent=... parameter or default first active agent when platform loads
  useEffect(() => {
    if (!availableAgents.length) return;
    const paramMarker = requestedAgentParam || "__default__";
    if (selectedAgentKey && initializedQueryRef.current === paramMarker) return;

    const resolved = resolveAgentByQueryParam(availableAgents, requestedAgentParam);
    if (!resolved) return;

    initializedQueryRef.current = paramMarker;
    setSelectedAgentKey(resolved.id);
    const nextSchema =
      agentSchemas[resolved.id] ||
      FALLBACK_AGENT_SCHEMAS[resolved.id] ||
      FALLBACK_AGENT_SCHEMAS.sara_post_admission;
    setStudentValues((prev) =>
      Object.keys(prev).length > 0
        ? mergeStudentValuesOnAgentSwitch(nextSchema, prev)
        : buildInitialValuesForSchema(nextSchema)
    );
    setFieldErrors({});
  }, [availableAgents, agentSchemas, requestedAgentParam, selectedAgentKey]);

  // Live call duration timer
  useEffect(() => {
    if (connectionStatus !== "connected") return;
    const timer = setInterval(() => {
      setElapsedSeconds((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, [connectionStatus]);

  // Keep transcript scrolled to newest turn
  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [transcript]);

  // Cleanup active voice session cleanly when navigating away
  useEffect(() => {
    return () => {
      const client = voiceClientRef.current;
      const sess = activeSessionRef.current;
      if (client) {
        void client.stop();
        voiceClientRef.current = null;
      }
      if (sess) {
        void backendApi.deletePlaygroundSession(sess.session_id).catch(() => {});
        activeSessionRef.current = null;
      }
    };
  }, []);

  const handleAgentSelect = (nextKey: string) => {
    if (isSessionBusy) return;
    const nextSchema =
      agentSchemas[nextKey] ||
      FALLBACK_AGENT_SCHEMAS[nextKey] ||
      FALLBACK_AGENT_SCHEMAS.sara_post_admission;
    setSelectedAgentKey(nextKey);
    setStudentValues((prev) => mergeStudentValuesOnAgentSwitch(nextSchema, prev));
    setFieldErrors({});
    setFormBannerError(null);
    setPromptOverrideId("");
  };

  const handleFieldChange = (key: string, value: unknown) => {
    if (isSessionBusy) return;
    setStudentValues((prev) => ({ ...prev, [key]: value }));
    if (fieldErrors[key]) {
      setFieldErrors((prev) => {
        const next = { ...prev };
        delete next[key];
        return next;
      });
    }
    setFormBannerError(null);
  };

  const handleFillSample = () => {
    if (isSessionBusy) return;
    setStudentValues(buildSampleValuesForSchema(activeSchema));
    setFieldErrors({});
    setFormBannerError(null);
  };

  const handleClearFields = () => {
    if (isSessionBusy) return;
    setStudentValues(buildInitialValuesForSchema(activeSchema));
    setFieldErrors({});
    setFormBannerError(null);
  };

  const startConversation = async () => {
    if (isSessionBusy) return;
    setErrorMessage(null);
    setEndedNotice(null);
    setFormBannerError(null);

    const clientErrors = validatePlaygroundStudentValues(activeSchema, studentValues);
    if (Object.keys(clientErrors).length > 0) {
      setFieldErrors(clientErrors);
      setFormBannerError("Please fix the highlighted student fields before starting.");
      return;
    }

    if (!API_CONFIGURED || dataMode !== "backend") {
      setErrorMessage(
        "Live backend API is not connected. Configure NEXT_PUBLIC_API_BASE_URL to start real-time browser voice sessions."
      );
      setConnectionStatus("error");
      return;
    }

    setTranscript([]);
    setElapsedSeconds(0);
    setMuted(false);
    setMicLevel(0);
    setAgentState("idle");

    let createdSession: PlaygroundSessionResponse | null = null;
    try {
      setConnectionStatus("connecting");
      const session = await backendApi.createPlaygroundSession({
        agent_key: selectedAgentKey || activeSchema.agent_key,
        student_data: studentValues,
        llm_profile_id: llmOverrideId || null,
        stt_profile_id: sttOverrideId || null,
        tts_profile_id: ttsOverrideId || null,
        prompt_id: promptOverrideId || null,
      });
      createdSession = session;
      setActiveSession(session);
      activeSessionRef.current = session;

      const client = new PlaygroundVoiceClient(API_BASE_URL, {
        onConnectionStatus: (st) => setConnectionStatus(st),
        onAgentState: (st) => setAgentState(st),
        onMicLevel: (lvl) => setMicLevel(lvl),
        onTranscript: (entry) => setTranscript((prev) => appendTranscriptTurn(prev, entry)),
        onError: (msg) => setErrorMessage(msg),
        onEnded: (info) => {
          activeSessionRef.current = null;
          voiceClientRef.current = null;
          setAgentState("idle");
          setMicLevel(0);
          const durLabel =
            typeof info.durationSeconds === "number"
              ? ` (${formatDuration(info.durationSeconds)})`
              : "";
          setEndedNotice(`Conversation ended${durLabel}. Click Restart to test again.`);
        },
      });
      voiceClientRef.current = client;
      await client.start(session);
    } catch (err) {
      if (createdSession) {
        void backendApi
          .deletePlaygroundSession(createdSession.session_id)
          .catch(() => {});
      }
      activeSessionRef.current = null;
      voiceClientRef.current = null;
      setConnectionStatus("error");
      setAgentState("idle");
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage(
          err instanceof Error ? err.message : "Failed to start Playground session."
        );
      }
    }
  };

  const handleToggleMute = () => {
    const nextMuted = !muted;
    setMuted(nextMuted);
    voiceClientRef.current?.setMuted(nextMuted);
  };

  const handleInterrupt = () => {
    voiceClientRef.current?.interruptAgent();
  };

  const handleEndSession = async () => {
    const client = voiceClientRef.current;
    const sess = activeSessionRef.current;
    voiceClientRef.current = null;
    activeSessionRef.current = null;

    if (client) {
      await client.stop();
    } else {
      setConnectionStatus("ended");
      setAgentState("idle");
    }
    if (sess) {
      void backendApi.deletePlaygroundSession(sess.session_id).catch(() => {});
    }
    setEndedNotice("Conversation ended cleanly.");
  };

  const handleRestart = async () => {
    if (isSessionBusy) {
      await handleEndSession();
    }
    await startConversation();
  };

  const connMeta = connectionBadgeMeta(connectionStatus);
  const agMeta = agentStateMeta(agentState);

  return (
    <div className="space-y-5 pb-24 lg:pb-6">
      {/* Top Banner */}
      <div className="rounded-xl border border-[#0056d2]/20 bg-gradient-to-r from-[#0056d2] to-[#003e9c] p-5 text-white shadow-sm">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-white/15 px-2.5 py-0.5 text-[11px] font-medium text-blue-50">
              <Radio className="h-3 w-3" />
              Direct Browser Cascade Audio • No Telephony / DB Polluted Calls
            </div>
            <h2 className="mt-2 text-lg font-bold tracking-tight sm:text-xl">
              Agent Playground — Real-Time Browser Voice Testing
            </h2>
            <p className="mt-1 max-w-2xl text-xs text-blue-100">
              Select any AI voice agent, enter dynamic student context, and speak directly through
              your desktop or mobile microphone to test Sarvam STT → Gemini LLM → Sarvam TTS end-to-end.
            </p>
          </div>
          {activeSession && (
            <div className="shrink-0 rounded-lg border border-white/20 bg-white/10 px-3.5 py-2 text-xs">
              <div className="text-[11px] text-blue-100">Session Slots</div>
              <div className="font-mono font-semibold text-white">
                {activeSession.active_session_count} / {activeSession.max_concurrent_sessions} active
              </div>
            </div>
          )}
        </div>
      </div>

      {dataMode !== "backend" && (
        <div className="flex items-start gap-2.5 rounded-xl border border-amber-300 bg-amber-50 p-4 text-xs text-amber-900">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <div>
            <div className="font-semibold">Demo Mode Detected — Live Backend Required</div>
            <p className="mt-0.5 text-amber-800">
              Browser voice streaming requires the FastAPI backend to be reachable via{" "}
              <code className="rounded bg-amber-100 px-1 py-0.5 font-mono">
                NEXT_PUBLIC_API_BASE_URL
              </code>
              . You can still inspect and validate each agent&apos;s student fields below.
            </p>
          </div>
        </div>
      )}

      {/* Main Responsive Split */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left Pane: Agent Selector & Dynamic Student Form */}
        <div className="space-y-4 lg:col-span-7">
          {/* Step 1: Agent Selection */}
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  1. Select AI Voice Agent
                </h3>
                <p className="text-xs text-slate-500">
                  Required student fields and system prompts update automatically for each agent.
                </p>
              </div>
              {loading && (
                <span className="inline-flex items-center gap-1 text-xs text-slate-500">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Syncing agents...
                </span>
              )}
            </div>

            <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
              {availableAgents.map((agent) => {
                const isSelected = agent.id === selectedAgentKey;
                return (
                  <button
                    key={agent.id}
                    type="button"
                    disabled={isSessionBusy}
                    onClick={() => handleAgentSelect(agent.id)}
                    className={`flex flex-col items-start rounded-xl border p-3 text-left transition ${
                      isSelected
                        ? "border-[#0056d2] bg-[#0056d2]/5 ring-1 ring-[#0056d2]"
                        : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50"
                    } ${isSessionBusy ? "cursor-not-allowed opacity-60" : ""}`}
                  >
                    <div className="flex w-full items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-900">
                        <Bot className="h-3.5 w-3.5 text-[#0056d2]" />
                        {agent.displayName}
                      </span>
                      <StatusBadge variant={agent.status === "active" ? "green" : "gray"}>
                        {agent.status}
                      </StatusBadge>
                    </div>
                    <span className="mt-1 line-clamp-2 text-[11px] text-slate-500">
                      {agent.description}
                    </span>
                    <span className="mt-2 font-mono text-[10px] text-slate-400">
                      {agent.id} • {agent.voiceName}
                    </span>
                  </button>
                );
              })}
            </div>
          </section>

          {/* Step 2: Dynamic Student Context */}
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  2. Student Context — {activeSchema.display_name}
                </h3>
                <p className="text-xs text-slate-500">{activeSchema.description}</p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={isSessionBusy}
                  onClick={handleFillSample}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                >
                  <Sparkles className="h-3 w-3 text-[#0056d2]" />
                  Fill Sample
                </button>
                <button
                  type="button"
                  disabled={isSessionBusy}
                  onClick={handleClearFields}
                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:opacity-50"
                >
                  Clear
                </button>
              </div>
            </div>

            {isSessionBusy && (
              <div className="mt-3 rounded-lg border border-blue-200 bg-blue-50 px-3 py-2 text-xs text-blue-800">
                Student context is locked while the voice conversation is active.
              </div>
            )}

            {formBannerError && (
              <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                {formBannerError}
              </div>
            )}

            <div className={`mt-4 ${isSessionBusy ? "pointer-events-none opacity-75" : ""}`}>
              <DynamicFieldRenderer
                schema={activeSchema}
                values={studentValues}
                onChange={handleFieldChange}
                fieldErrors={fieldErrors}
              />
            </div>

            {/* Optional Advanced Provider Overrides */}
            <div className="mt-5 border-t border-slate-100 pt-3">
              <button
                type="button"
                onClick={() => setShowOverrides((v) => !v)}
                className="flex w-full items-center justify-between text-xs font-medium text-slate-600 hover:text-slate-900"
              >
                <span>Optional Provider &amp; Prompt Overrides (Defaults Auto-Resolved)</span>
                {showOverrides ? (
                  <ChevronUp className="h-4 w-4" />
                ) : (
                  <ChevronDown className="h-4 w-4" />
                )}
              </button>

              {showOverrides && (
                <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <label className="block text-xs">
                    <span className="font-medium text-slate-700">LLM Profile</span>
                    <select
                      disabled={isSessionBusy}
                      value={llmOverrideId}
                      onChange={(e) => setLlmOverrideId(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs text-slate-800"
                    >
                      <option value="">
                        Platform Default ({settings?.defaultLlmProfileId ? "Configured" : "First Active"})
                      </option>
                      {llmProfiles.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.profileName} ({p.providerName} • {p.model})
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="block text-xs">
                    <span className="font-medium text-slate-700">STT Profile</span>
                    <select
                      disabled={isSessionBusy}
                      value={sttOverrideId}
                      onChange={(e) => setSttOverrideId(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs text-slate-800"
                    >
                      <option value="">
                        Platform Default ({settings?.defaultSttProfileId ? "Configured" : "First Active"})
                      </option>
                      {sttProfiles.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.profileName} ({p.providerName} • {p.model})
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="block text-xs">
                    <span className="font-medium text-slate-700">TTS Profile</span>
                    <select
                      disabled={isSessionBusy}
                      value={ttsOverrideId}
                      onChange={(e) => setTtsOverrideId(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs text-slate-800"
                    >
                      <option value="">
                        Platform Default ({settings?.defaultTtsProfileId ? "Configured" : "First Active"})
                      </option>
                      {ttsProfiles.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.profileName} ({p.providerName} • {p.voice || p.model})
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="block text-xs">
                    <span className="font-medium text-slate-700">Prompt Selection</span>
                    <select
                      disabled={isSessionBusy}
                      value={promptOverrideId}
                      onChange={(e) => setPromptOverrideId(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs text-slate-800"
                    >
                      <option value="">Latest Active Published Prompt</option>
                      {agentPrompts.map((pr) => (
                        <option key={pr.id} value={pr.id}>
                          {pr.name} (v{pr.version})
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
              )}
            </div>
          </section>
        </div>

        {/* Right Pane: Voice Session Controls & Live Transcript */}
        <div className="space-y-4 lg:col-span-5">
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:sticky lg:top-20">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-900">
                3. Live Voice Console
              </h3>
              <div className="flex flex-wrap items-center gap-1.5">
                <StatusBadge variant={connMeta.variant}>{connMeta.label}</StatusBadge>
                <StatusBadge variant={agMeta.variant}>{agMeta.label}</StatusBadge>
              </div>
            </div>

            {/* Audio Visual Meter & Session Clock */}
            <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50 p-4">
              <div className="flex items-center justify-between text-xs text-slate-600">
                <span className="inline-flex items-center gap-1.5 font-medium">
                  {agentState === "speaking" ? (
                    <Volume2 className="h-4 w-4 text-[#0056d2]" />
                  ) : (
                    <Waves className="h-4 w-4 text-emerald-600" />
                  )}
                  {selectedAgent?.displayName || activeSchema.display_name}
                </span>
                <span className="font-mono text-xs font-semibold text-slate-800">
                  {formatDuration(elapsedSeconds)}
                  {activeSession
                    ? ` / ${formatDuration(activeSession.max_session_seconds)}`
                    : ""}
                </span>
              </div>

              {/* Microphone Energy Bar */}
              <div className="mt-3">
                <div className="mb-1 flex items-center justify-between text-[11px] text-slate-500">
                  <span>{muted ? "Microphone Muted" : "Microphone Input Level"}</span>
                  <span>{Math.round(micLevel * 100)}%</span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                  <div
                    className={`h-full rounded-full transition-all duration-75 ${
                      muted
                        ? "bg-slate-400"
                        : micLevel > 0.55
                          ? "bg-emerald-500"
                          : "bg-[#0056d2]"
                    }`}
                    style={{ width: `${Math.max(muted ? 0 : 4, Math.round(micLevel * 100))}%` }}
                  />
                </div>
              </div>

              {/* Control Buttons (Large touch targets on mobile & laptop) */}
              <div className="mt-4 grid grid-cols-2 gap-2.5">
                {!isSessionBusy ? (
                  <button
                    type="button"
                    onClick={startConversation}
                    className="col-span-2 inline-flex min-h-[46px] items-center justify-center gap-2 rounded-xl bg-[#0056d2] px-4 py-2.5 text-xs font-semibold text-white shadow-sm hover:bg-[#003e9c]"
                  >
                    <Mic className="h-4 w-4" />
                    {transcript.length > 0 || connectionStatus === "ended"
                      ? "Restart Conversation"
                      : "Start Conversation"}
                  </button>
                ) : (
                  <>
                    <button
                      type="button"
                      onClick={handleToggleMute}
                      className={`inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold transition ${
                        muted
                          ? "border-amber-300 bg-amber-50 text-amber-800 hover:bg-amber-100"
                          : "border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
                      }`}
                    >
                      {muted ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
                      {muted ? "Unmute Mic" : "Mute Mic"}
                    </button>

                    <button
                      type="button"
                      onClick={handleInterrupt}
                      disabled={connectionStatus !== "connected"}
                      className={`inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold transition ${
                        agentState === "speaking"
                          ? "border-[#0056d2] bg-[#0056d2]/10 text-[#0056d2] hover:bg-[#0056d2]/20"
                          : "border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
                      } disabled:opacity-50`}
                    >
                      <Hand className="h-4 w-4" />
                      Interrupt Agent
                    </button>

                    <button
                      type="button"
                      onClick={handleEndSession}
                      className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-xl bg-rose-600 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-700"
                    >
                      <PhoneOff className="h-4 w-4" />
                      End Call
                    </button>

                    <button
                      type="button"
                      onClick={handleRestart}
                      className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                    >
                      <RotateCcw className="h-4 w-4" />
                      Restart
                    </button>
                  </>
                )}
              </div>
            </div>

            {errorMessage && (
              <div className="mt-3 flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                <span>{errorMessage}</span>
              </div>
            )}

            {endedNotice && !errorMessage && (
              <div className="mt-3 flex items-start gap-2 rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-xs text-emerald-800">
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                <span>{endedNotice}</span>
              </div>
            )}

            {/* Live Transcript Timeline */}
            <div className="mt-4">
              <div className="mb-2 flex items-center justify-between text-xs font-semibold text-slate-700">
                <span>Live Transcript</span>
                <span className="font-normal text-slate-400">
                  {transcript.length} {transcript.length === 1 ? "turn" : "turns"}
                </span>
              </div>

              <div className="max-h-[420px] min-h-[240px] space-y-2.5 overflow-y-auto rounded-xl border border-slate-200 bg-slate-50/70 p-3">
                {transcript.length === 0 ? (
                  <div className="flex h-[210px] flex-col items-center justify-center text-center text-xs text-slate-400">
                    <Mic className="mb-2 h-6 w-6 text-slate-300" />
                    <p>Start the conversation to hear the opening greeting</p>
                    <p className="mt-0.5 text-[11px]">
                      and speak naturally with the agent in English, Hindi, or Hinglish.
                    </p>
                  </div>
                ) : (
                  transcript.map((item) => {
                    const isUser =
                      item.speaker.toLowerCase() === "user" ||
                      item.speaker.toLowerCase() === "student";
                    return (
                      <div
                        key={item.id}
                        className={`rounded-xl border p-3 text-xs ${
                          isUser
                            ? "ml-6 border-slate-200 bg-white text-slate-800"
                            : "mr-6 border-[#0056d2]/20 bg-[#0056d2]/5 text-slate-900"
                        }`}
                      >
                        <div className="mb-1 flex flex-wrap items-center justify-between gap-1.5">
                          <span className="inline-flex items-center gap-1 font-semibold">
                            {isUser ? (
                              <>
                                <User className="h-3 w-3 text-slate-500" />
                                Student (You)
                              </>
                            ) : (
                              <>
                                <Bot className="h-3 w-3 text-[#0056d2]" />
                                {selectedAgent?.displayName || "Agent"}
                              </>
                            )}
                          </span>
                          <div className="flex items-center gap-1.5 text-[10px] text-slate-400">
                            {item.workflowStage && (
                              <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-slate-600">
                                {item.workflowStage}
                              </span>
                            )}
                            {item.interrupted && (
                              <span className="rounded bg-amber-100 px-1.5 py-0.5 font-medium text-amber-800">
                                interrupted
                              </span>
                            )}
                          </div>
                        </div>
                        <p className="whitespace-pre-wrap leading-relaxed">{item.text}</p>
                      </div>
                    );
                  })
                )}
                <div ref={transcriptEndRef} />
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
