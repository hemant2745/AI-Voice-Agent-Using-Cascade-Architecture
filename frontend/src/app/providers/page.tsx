"use client";

import React, { useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Edit3,
  Mic,
  Phone,
  Plus,
  Star,
  Trash2,
  Volume2,
  Wifi,
} from "lucide-react";
import { usePlatform } from "@/context/PlatformContext";
import {
  sanitizeProviderErrorMessage,
  validateProviderCredentialInput,
} from "@/lib/providerCredentials";
import { StatusBadge, statusToVariant } from "@/components/ui/Badges";
import { Modal } from "@/components/ui/Modal";
import type { ProviderCategory, ProviderProfile } from "@/types/platform";

const CATEGORY_TABS: {
  id: ProviderCategory;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  { id: "llm", label: "LLM Providers", icon: Cpu },
  { id: "stt", label: "STT Providers", icon: Mic },
  { id: "tts", label: "TTS Providers", icon: Volume2 },
  { id: "telephony", label: "Telephony Providers", icon: Phone },
];

export default function ProvidersPage() {
  const {
    providers,
    providerProfiles,
    addProviderProfile,
    updateProviderProfile,
    deleteProviderProfile,
    setDefaultProviderProfile,
    testProviderConnection,
    loading,
  } = usePlatform();

  const [activeTab, setActiveTab] = useState<ProviderCategory>("llm");
  const [testingId, setTestingId] = useState<string | null>(null);
  const [modalOpen, setModalOpen] = useState(false);
  const [editingProfile, setEditingProfile] = useState<ProviderProfile | null>(null);

  const [providerKey, setProviderKey] = useState("");
  const [profileName, setProfileName] = useState("");
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [model, setModel] = useState("");
  const [voice, setVoice] = useState("");
  const [language, setLanguage] = useState("auto");
  const [endpointUrl, setEndpointUrl] = useState("");
  const [status, setStatus] = useState<"active" | "inactive">("active");
  const [isDefault, setIsDefault] = useState(false);
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const categoryCatalog = providers.filter((p) => p.category === activeTab);
  const categoryProfiles = providerProfiles.filter((p) => p.category === activeTab);

  const closeModal = () => {
    setModalOpen(false);
    setApiKeyInput("");
    setFormError(null);
  };

  const openAddModal = () => {
    const first = categoryCatalog[0];
    setEditingProfile(null);
    setProviderKey(first?.key ?? "");
    setProfileName("");
    setApiKeyInput("");
    setFormError(null);
    setModel(first?.supportedModels[0] ?? "");
    setVoice(first?.supportedVoices[0] ?? "");
    setLanguage(first?.supportedLanguages[0] ?? "auto");
    setEndpointUrl("");
    setStatus(activeTab === "telephony" ? "inactive" : "active");
    setIsDefault(false);
    setModalOpen(true);
  };

  const openEditModal = (prof: ProviderProfile) => {
    setEditingProfile(prof);
    setProviderKey(prof.providerKey);
    setProfileName(prof.profileName);
    setApiKeyInput("");
    setFormError(null);
    setModel(prof.model);
    setVoice(prof.voice);
    setLanguage(prof.language);
    setEndpointUrl(prof.endpointUrl);
    setStatus(prof.status);
    setIsDefault(prof.isDefault);
    setModalOpen(true);
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    const validationErr = validateProviderCredentialInput({
      isEditing: Boolean(editingProfile),
      category: activeTab,
      apiKey: apiKeyInput,
    });
    if (validationErr) {
      setFormError(validationErr);
      return;
    }

    const matchedCatalog = categoryCatalog.find((p) => p.key === providerKey);
    const providerName = matchedCatalog?.name ?? providerKey;
    const rawKey = apiKeyInput.trim();
    // Clear transient credential input immediately before dispatching save request.
    setApiKeyInput("");
    setFormError(null);
    setSaving(true);

    try {
      if (editingProfile) {
        await updateProviderProfile(editingProfile.id, {
          profileName: profileName.trim(),
          ...(rawKey ? { apiKey: rawKey } : {}),
          model: model.trim(),
          voice: voice.trim(),
          language: language.trim(),
          endpointUrl: endpointUrl.trim(),
          status,
          isDefault,
          extraSettings: editingProfile.extraSettings,
        });
      } else {
        await addProviderProfile({
          category: activeTab,
          providerKey,
          providerName,
          profileName: profileName.trim(),
          ...(rawKey ? { apiKey: rawKey } : {}),
          model: model.trim(),
          voice: voice.trim(),
          language: language.trim(),
          endpointUrl: endpointUrl.trim(),
          status,
          isDefault,
          extraSettings: {},
        });
      }
      setModalOpen(false);
    } catch (err) {
      setFormError(sanitizeProviderErrorMessage(err, rawKey));
    } finally {
      setSaving(false);
    }
  };

  const handleTest = async (id: string) => {
    setTestingId(id);
    await testProviderConnection(id);
    setTestingId(null);
  };

  if (loading) {
    return (
      <div className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white" />
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Provider Configurations
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Save multiple profiles per provider so campaigns can snapshot independent configurations. Test Connection runs a simulated demo check without external network calls.
          </p>
        </div>
        <button
          type="button"
          onClick={openAddModal}
          className="inline-flex items-center gap-1.5 rounded-lg bg-[#0056d2] px-4 py-2 text-xs font-semibold text-white hover:bg-[#003e9c]"
        >
          <Plus className="h-4 w-4" />
          Add Configuration
        </button>
      </div>

      {/* Category Tabs */}
      <div className="flex flex-wrap gap-2">
        {CATEGORY_TABS.map((tab) => {
          const Icon = tab.icon;
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`inline-flex items-center gap-2 rounded-xl border px-4 py-2.5 text-xs font-semibold transition-colors ${
                active
                  ? "border-[#0056d2] bg-[#0056d2] text-white"
                  : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
              }`}
            >
              <Icon className="h-4 w-4" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {activeTab === "telephony" && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900">
          <strong>Future Telephony Integration Notice:</strong> Exotel, Twilio, Plivo, and SIP-based adapters are shown as Phase 4/5 configuration placeholders. No telephony provider is connected in Phase 2 Demo Mode.
        </div>
      )}

      {/* Profile Cards */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {categoryProfiles.map((prof) => (
          <div
            key={prof.id}
            className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-xs"
          >
            <div>
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-sm font-semibold text-slate-900">
                      {prof.profileName}
                    </h3>
                    {prof.isDefault && (
                      <StatusBadge variant="blue">
                        <Star className="h-3 w-3" /> Default
                      </StatusBadge>
                    )}
                    <StatusBadge variant={statusToVariant(prof.status)}>
                      {prof.status === "active" ? "Active" : "Inactive"}
                    </StatusBadge>
                  </div>
                  <div className="mt-0.5 text-xs font-medium text-[#0056d2]">
                    {prof.providerName}
                  </div>
                </div>
              </div>

              <dl className="mt-4 grid grid-cols-2 gap-3 rounded-xl bg-[#f4f7fc] p-3 text-xs">
                <div>
                  <dt className="text-slate-500">Model</dt>
                  <dd className="font-mono font-semibold text-slate-900">{prof.model}</dd>
                </div>
                <div>
                  <dt className="text-slate-500">API Key</dt>
                  <dd className="font-mono text-slate-700">{prof.maskedApiKey}</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Language</dt>
                  <dd className="text-slate-800">{prof.language}</dd>
                </div>
                {prof.voice ? (
                  <div>
                    <dt className="text-slate-500">Voice</dt>
                    <dd className="font-mono text-slate-800">{prof.voice}</dd>
                  </div>
                ) : (
                  <div>
                    <dt className="text-slate-500">Endpoint</dt>
                    <dd className="truncate font-mono text-[11px] text-slate-600">
                      {prof.endpointUrl || "Provider default"}
                    </dd>
                  </div>
                )}
              </dl>

              {prof.lastTestResult && (
                <div
                  className={`mt-3 flex items-center gap-2 rounded-lg px-3 py-2 text-xs ${
                    prof.lastTestResult.ok
                      ? "bg-emerald-50 text-emerald-800"
                      : "bg-amber-50 text-amber-800"
                  }`}
                >
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                  <span>
                    {prof.lastTestResult.message}{" "}
                    {prof.lastTestResult.latencyMs > 0
                      ? `(${prof.lastTestResult.latencyMs} ms simulated)`
                      : ""}
                  </span>
                </div>
              )}
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3">
              <button
                type="button"
                disabled={testingId === prof.id}
                onClick={() => void handleTest(prof.id)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#0056d2] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#003e9c] disabled:opacity-50"
              >
                <Wifi className="h-3.5 w-3.5" />
                {testingId === prof.id ? "Testing..." : "Test Connection"}
              </button>
              <button
                type="button"
                onClick={() => openEditModal(prof)}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Edit3 className="h-3.5 w-3.5" /> Edit
              </button>
              {!prof.isDefault && (
                <button
                  type="button"
                  onClick={() => setDefaultProviderProfile(activeTab, prof.id)}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  Set as Default
                </button>
              )}
              <button
                type="button"
                onClick={() => deleteProviderProfile(prof.id)}
                className="ml-auto inline-flex items-center gap-1 rounded-lg border border-rose-200 px-2.5 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-50"
              >
                <Trash2 className="h-3.5 w-3.5" /> Delete
              </button>
            </div>
          </div>
        ))}
      </div>

      {/* Add / Edit Modal */}
      <Modal
        open={modalOpen}
        onClose={closeModal}
        title={editingProfile ? "Edit Provider Configuration" : "Add Provider Configuration"}
        subtitle="Credentials are transmitted once for server-side encryption and never stored in browser state."
        maxWidthClass="max-w-lg"
      >
        <form onSubmit={(e) => void handleSave(e)} className="space-y-3 text-xs">
          {formError && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
              {formError}
            </div>
          )}
          <label className="block">
            <span className="font-medium text-slate-700">Provider</span>
            <select
              disabled={Boolean(editingProfile)}
              value={providerKey}
              onChange={(e) => {
                const chosen = categoryCatalog.find((p) => p.key === e.target.value);
                setProviderKey(e.target.value);
                if (chosen) {
                  setModel(chosen.supportedModels[0] ?? "");
                  setVoice(chosen.supportedVoices[0] ?? "");
                }
              }}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
            >
              {categoryCatalog.map((p) => (
                <option key={p.key} value={p.key}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>

          <label className="block">
            <span className="font-medium text-slate-700">Profile Name *</span>
            <input
              type="text"
              required
              placeholder="e.g., Gemini Primary — Low Latency"
              value={profileName}
              onChange={(e) => setProfileName(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
            />
          </label>

          <label className="block">
            <span className="font-medium text-slate-700">
              API Key
              {!editingProfile && activeTab !== "telephony" ? " *" : ""}
            </span>
            <input
              type="password"
              autoComplete="new-password"
              spellCheck={false}
              required={!editingProfile && activeTab !== "telephony"}
              placeholder={
                editingProfile
                  ? "Leave blank to retain saved credential"
                  : "Enter provider API key"
              }
              value={apiKeyInput}
              onChange={(e) => {
                setApiKeyInput(e.target.value);
                if (formError) setFormError(null);
              }}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 font-mono"
            />
            <span className="mt-1 block text-[11px] text-slate-500">
              {editingProfile
                ? `Leave blank to retain the currently saved credential (${editingProfile.maskedApiKey}); enter a new key to rotate it.`
                : activeTab === "telephony"
                  ? "Optional auth token; encrypted server-side if provided."
                  : "Required for LLM, STT, and TTS providers. Encrypted server-side before saving."}
            </span>
          </label>

          <div className="grid grid-cols-2 gap-3">
            <label className="block">
              <span className="font-medium text-slate-700">Model *</span>
              <input
                type="text"
                required
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
              />
            </label>
            <label className="block">
              <span className="font-medium text-slate-700">Language</span>
              <input
                type="text"
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
              />
            </label>
          </div>

          {activeTab === "tts" && (
            <label className="block">
              <span className="font-medium text-slate-700">Voice / Speaker</span>
              <input
                type="text"
                value={voice}
                onChange={(e) => setVoice(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
              />
            </label>
          )}

          <label className="block">
            <span className="font-medium text-slate-700">Endpoint / Base URL (Optional)</span>
            <input
              type="text"
              placeholder="https://..."
              value={endpointUrl}
              onChange={(e) => setEndpointUrl(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
            />
          </label>

          <div className="flex items-center justify-between pt-1">
            <label className="flex items-center gap-2 font-medium text-slate-700">
              <input
                type="checkbox"
                checked={isDefault}
                onChange={(e) => setIsDefault(e.target.checked)}
              />
              Set as default {activeTab.toUpperCase()} profile
            </label>
            <select
              aria-label="Profile status"
              value={status}
              onChange={(e) => setStatus(e.target.value as "active" | "inactive")}
              className="rounded-lg border border-slate-200 px-2.5 py-1.5"
            >
              <option value="active">Active</option>
              <option value="inactive">Inactive</option>
            </select>
          </div>

          <div className="flex justify-end gap-2 pt-3">
            <button
              type="button"
              disabled={saving}
              onClick={closeModal}
              className="rounded-lg border border-slate-200 px-4 py-2 text-slate-700 disabled:opacity-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={saving}
              className="rounded-lg bg-[#0056d2] px-4 py-2 font-semibold text-white hover:bg-[#003e9c] disabled:opacity-50"
            >
              {saving ? "Saving..." : "Save Profile"}
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
}
