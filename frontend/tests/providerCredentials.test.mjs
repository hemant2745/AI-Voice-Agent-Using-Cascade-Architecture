import assert from "node:assert/strict";
import test from "node:test";
import {
  buildCreateProviderPayload,
  buildUpdateProviderPayload,
  maskCredentialPreview,
  sanitizeProviderErrorMessage,
  validateProviderCredentialInput,
} from "../src/lib/providerCredentials.ts";

test("creating a provider profile sends the actual raw api_key unmasked", () => {
  const rawKey = "AIzaSyActualRealGeminiKeyValue12345";
  const payload = buildCreateProviderPayload({
    category: "llm",
    providerKey: "gemini",
    providerName: "Google Gemini",
    profileName: "Gemini Production",
    apiKey: `  ${rawKey}  `,
    model: "gemini-3.5-flash-lite",
    voice: "",
    language: "auto",
    endpointUrl: "https://generativelanguage.googleapis.com",
    status: "active",
    isDefault: true,
    extraSettings: {},
  });

  assert.equal(payload.api_key, rawKey);
  assert.ok(!String(payload.api_key).includes("••"));
  assert.equal(payload.name, "Gemini Production");
  assert.equal(payload.provider_type, "llm");
  assert.equal(payload.is_default, true);
  assert.equal(payload.is_active, true);
});

test("editing a provider profile without entering a new key omits api_key completely", () => {
  const payloadBlank = buildUpdateProviderPayload({
    profileName: "Gemini Updated",
    apiKey: "",
    model: "gemini-3.5-flash",
    voice: "",
    language: "hi-IN",
    endpointUrl: "",
    status: "active",
    isDefault: true,
  });

  assert.equal("api_key" in payloadBlank, false);
  assert.equal(payloadBlank.api_key, undefined);
  assert.equal(payloadBlank.name, "Gemini Updated");
  assert.equal(payloadBlank.model_name, "gemini-3.5-flash");
  assert.equal(payloadBlank.is_default, true);

  const payloadWhitespace = buildUpdateProviderPayload({
    profileName: "Gemini Whitespace",
    apiKey: "   ",
  });
  assert.equal("api_key" in payloadWhitespace, false);
});

test("editing a provider profile with a new key sends the replacement api_key", () => {
  const rotatedKey = "sarvam_live_rotated_key_99887766";
  const payload = buildUpdateProviderPayload({
    profileName: "Sarvam TTS Live",
    apiKey: rotatedKey,
    model: "bulbul:v4-flash",
    voice: "aparna_hi_customer",
    language: "auto",
    status: "active",
  });

  assert.equal(payload.api_key, rotatedKey);
  assert.ok(!String(payload.api_key).includes("••"));
});

test("credential validation requires API key for new LLM/STT/TTS profiles and retains on edit", () => {
  assert.ok(
    validateProviderCredentialInput({
      isEditing: false,
      category: "llm",
      apiKey: "",
    })
  );
  assert.ok(
    validateProviderCredentialInput({
      isEditing: false,
      category: "stt",
      apiKey: "   ",
    })
  );
  assert.equal(
    validateProviderCredentialInput({
      isEditing: false,
      category: "tts",
      apiKey: "sarvam_key_123456",
    }),
    null
  );
  assert.equal(
    validateProviderCredentialInput({
      isEditing: true,
      category: "llm",
      apiKey: "",
    }),
    null
  );
  assert.equal(
    validateProviderCredentialInput({
      isEditing: false,
      category: "telephony",
      apiKey: "",
    }),
    null
  );
});

test("raw credentials are never exposed in masked previews or sanitized notifications", () => {
  const secret = "AIzaVerySecretKeyValue987654321";
  const masked = maskCredentialPreview(secret);
  assert.equal(masked, "AIza••••••••21");
  assert.ok(!masked.includes(secret));

  const errMsg = sanitizeProviderErrorMessage(
    new Error(`Backend rejected key ${secret} with gsk_abc123456789xyz`),
    secret
  );
  assert.ok(!errMsg.includes(secret));
  assert.ok(!errMsg.includes("gsk_abc123456789xyz"));
  assert.ok(errMsg.includes("[REDACTED]"));
});
