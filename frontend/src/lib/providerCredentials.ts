import type {
  AddProviderProfileInput,
  ProviderCategory,
  UpdateProviderProfilePatch,
} from "../types/platform.ts";

export interface CreateProviderApiPayload {
  name: string;
  provider_type: ProviderCategory;
  provider_name: string;
  model_name: string;
  voice_name: string | null;
  api_key?: string;
  is_default: boolean;
  is_active: boolean;
  configuration: Record<string, unknown>;
}

export interface UpdateProviderApiPayload {
  name?: string;
  model_name?: string;
  voice_name?: string | null;
  api_key?: string;
  is_default?: boolean;
  is_active?: boolean;
  configuration?: Record<string, unknown>;
}

export function maskCredentialPreview(rawSecret: string | undefined | null): string {
  const cleaned = (rawSecret || "").trim();
  if (!cleaned) return "Not configured";
  if (cleaned.length <= 6) return "••••••••";
  return `${cleaned.slice(0, 4)}••••••••${cleaned.slice(-2)}`;
}

export function validateProviderCredentialInput(params: {
  isEditing: boolean;
  category: ProviderCategory;
  apiKey: string;
}): string | null {
  const trimmed = (params.apiKey || "").trim();
  if (
    !params.isEditing &&
    (params.category === "llm" || params.category === "stt" || params.category === "tts") &&
    !trimmed
  ) {
    return "API Key is required when creating an LLM, STT, or TTS provider profile.";
  }
  return null;
}

export function buildCreateProviderPayload(
  profile: AddProviderProfileInput
): CreateProviderApiPayload {
  const rawKey = (profile.apiKey ?? "").trim();
  const payload: CreateProviderApiPayload = {
    name: profile.profileName.trim(),
    provider_type: profile.category,
    provider_name: profile.providerKey.trim(),
    model_name: profile.model.trim(),
    voice_name: profile.voice.trim() ? profile.voice.trim() : null,
    is_default: Boolean(profile.isDefault),
    is_active: profile.status === "active",
    configuration: {
      ...(profile.extraSettings || {}),
      language: (profile.language || "auto").trim() || "auto",
      endpoint_url: (profile.endpointUrl || "").trim(),
    },
  };
  if (rawKey) {
    payload.api_key = rawKey;
  }
  return payload;
}

export function buildUpdateProviderPayload(
  patch: UpdateProviderProfilePatch
): UpdateProviderApiPayload {
  const payload: UpdateProviderApiPayload = {};
  if (patch.profileName !== undefined) {
    payload.name = patch.profileName.trim();
  }
  if (patch.model !== undefined) {
    payload.model_name = patch.model.trim();
  }
  if (patch.voice !== undefined) {
    const trimmedVoice = patch.voice.trim();
    payload.voice_name = trimmedVoice || null;
  }
  if (patch.status !== undefined) {
    payload.is_active = patch.status === "active";
  }
  if (patch.isDefault !== undefined) {
    payload.is_default = patch.isDefault;
  }
  if (
    patch.language !== undefined ||
    patch.endpointUrl !== undefined ||
    patch.extraSettings !== undefined
  ) {
    payload.configuration = {
      ...(patch.extraSettings || {}),
      ...(patch.language !== undefined
        ? { language: patch.language.trim() || "auto" }
        : {}),
      ...(patch.endpointUrl !== undefined
        ? { endpoint_url: patch.endpointUrl.trim() }
        : {}),
    };
  }
  const rawKey = (patch.apiKey ?? "").trim();
  if (rawKey) {
    payload.api_key = rawKey;
  }
  return payload;
}

export function sanitizeProviderErrorMessage(
  err: unknown,
  transientSecret?: string
): string {
  const base = err instanceof Error ? err.message : String(err || "Provider operation failed.");
  let safe = base
    .replace(/\bAIza[0-9A-Za-z\-_]{10,}\b/g, "[REDACTED]")
    .replace(/\bsk-[0-9A-Za-z\-_]{10,}\b/g, "[REDACTED]")
    .replace(/\bgsk_[0-9A-Za-z\-_]{10,}\b/g, "[REDACTED]")
    .replace(/Bearer\s+[A-Za-z0-9\-._~+/]+=*/gi, "Bearer [REDACTED]");
  const trimmedSecret = (transientSecret || "").trim();
  if (trimmedSecret && safe.includes(trimmedSecret)) {
    safe = safe.split(trimmedSecret).join("[REDACTED]");
  }
  return safe;
}
