import type { PlatformSettings } from "@/types/platform";

export const INITIAL_PLATFORM_SETTINGS: PlatformSettings = {
  platformName: "College Vidya AI Voice Calling Platform",
  organization: "College Vidya",
  demoMode: true,
  defaultLlmProfileId: "prof_llm_gemini_primary",
  defaultSttProfileId: "prof_stt_sarvam_default",
  defaultTtsProfileId: "prof_tts_sarvam_aparna",
  defaultTelephonyProfileId: "prof_tel_exotel_planned",
  defaultLanguage: "auto (Hindi / Hinglish / English)",
  defaultTimezone: "Asia/Kolkata (IST, UTC+05:30)",
  defaultMaxAttempts: 3,
  defaultRetryIntervalMinutes: 60,
  callingWindowStart: "09:30",
  callingWindowEnd: "20:00",
  concurrencyStatus: "not_configured",
  concurrencyPlaceholderLimit: null,
  concurrencyNote:
    "Pending backend implementation: distributed concurrency limits, Redis worker pools, and telephony channel caps will be configured in Phase 3+.",
};
