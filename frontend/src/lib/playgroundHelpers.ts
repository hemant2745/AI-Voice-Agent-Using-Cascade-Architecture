import type {
  Agent,
  AgentStudentSchema,
  PlaygroundTranscriptItem,
} from "../types/platform.ts";

export function derivePlaygroundWebSocketUrl(
  apiBaseUrl: string,
  serverWsUrl: string
): string {
  const trimmedServer = (serverWsUrl || "").trim();
  const trimmedApi = (apiBaseUrl || "").trim().replace(/\/$/, "");

  if (trimmedServer.startsWith("wss://") || trimmedServer.startsWith("ws://")) {
    if (trimmedApi.startsWith("https://") && trimmedServer.startsWith("ws://")) {
      return "wss://" + trimmedServer.slice("ws://".length);
    }
    return trimmedServer;
  }

  if (!trimmedApi) {
    return trimmedServer;
  }

  const wsBase = trimmedApi.startsWith("https://")
    ? "wss://" + trimmedApi.slice("https://".length)
    : trimmedApi.startsWith("http://")
      ? "ws://" + trimmedApi.slice("http://".length)
      : trimmedApi;

  if (!trimmedServer) {
    return wsBase;
  }
  return trimmedServer.startsWith("/")
    ? `${wsBase}${trimmedServer}`
    : `${wsBase}/${trimmedServer}`;
}

export function isValidPlaygroundIndianPhone(raw: string): boolean {
  const digits = raw.replace(/[^\d+]/g, "");
  return /^(\+91)?[6-9]\d{9}$/.test(digits);
}

export function buildInitialValuesForSchema(
  schema: AgentStudentSchema
): Record<string, unknown> {
  const initial: Record<string, unknown> = {};
  for (const field of schema.fields) {
    if (field.default_value !== undefined && field.default_value !== null) {
      initial[field.key] = field.default_value;
    } else if (field.field_type === "boolean" && field.nullable) {
      initial[field.key] = null;
    } else if (field.field_type === "multi_select") {
      initial[field.key] = [];
    } else {
      initial[field.key] = "";
    }
  }
  return initial;
}

export function mergeStudentValuesOnAgentSwitch(
  nextSchema: AgentStudentSchema,
  prevValues: Record<string, unknown>
): Record<string, unknown> {
  const base = buildInitialValuesForSchema(nextSchema);
  for (const field of nextSchema.fields) {
    if (prevValues[field.key] !== undefined && prevValues[field.key] !== "") {
      base[field.key] = prevValues[field.key];
      continue;
    }
    for (const alias of field.aliases || []) {
      if (prevValues[alias] !== undefined && prevValues[alias] !== "") {
        base[field.key] = prevValues[alias];
        break;
      }
    }
  }
  // Common cross-agent student identifiers
  const prevCourse = prevValues.course_name ?? prevValues.program_name;
  const prevUniv = prevValues.university_name ?? prevValues.preferred_university;
  for (const field of nextSchema.fields) {
    if (
      (field.key === "course_name" || field.key === "program_name") &&
      !base[field.key] &&
      prevCourse
    ) {
      base[field.key] = prevCourse;
    }
    if (
      (field.key === "university_name" || field.key === "preferred_university") &&
      !base[field.key] &&
      prevUniv
    ) {
      base[field.key] = prevUniv;
    }
  }
  return base;
}

export function buildSampleValuesForSchema(
  schema: AgentStudentSchema
): Record<string, unknown> {
  const sample = buildInitialValuesForSchema(schema);
  for (const field of schema.fields) {
    const k = field.key;
    if (k === "student_name") {
      sample[k] = "Aarav Sharma";
    } else if (k === "phone_number") {
      sample[k] = "+919876543210";
    } else if (k === "email") {
      sample[k] = "aarav.sharma@example.com";
    } else if (k === "university_name" || k === "preferred_university") {
      sample[k] = field.options?.[0] || "Amity University Online";
    } else if (k === "course_name" || k === "program_name") {
      sample[k] = field.options?.[0] || "Online MBA";
    } else if (k === "specialization" || k === "diploma_specialization") {
      sample[k] = field.options?.[0] || "Computer Science Engineering";
    } else if (k === "mentor_name") {
      sample[k] = "Priya Verma";
    } else if (k === "qualification") {
      sample[k] = field.options?.[0] || "Diploma (10+3 / 12+2)";
    } else if (k === "city") {
      sample[k] = "Noida";
    } else if (k === "work_experience_years") {
      sample[k] = 2;
    } else if (k === "lead_source") {
      sample[k] = field.options?.[0] || "Website";
    } else if (k === "call_goal") {
      sample[k] = "Verify onboarding status and explain next steps";
    } else if (k === "telegram_invite_link") {
      sample[k] = "https://t.me/+CollegeVidyaCreatorDemo";
    } else if (field.field_type === "dropdown" && field.options?.length) {
      sample[k] = field.options[0];
    } else if (field.field_type === "boolean") {
      sample[k] = field.nullable ? null : true;
    } else if (field.required) {
      sample[k] = field.placeholder || `Sample ${field.label}`;
    }
  }
  return sample;
}

export function validatePlaygroundStudentValues(
  schema: AgentStudentSchema,
  values: Record<string, unknown>
): Record<string, string> {
  const errors: Record<string, string> = {};
  for (const field of schema.fields) {
    const raw = values[field.key];
    const strVal =
      raw === null || raw === undefined
        ? ""
        : Array.isArray(raw)
          ? raw.join(", ").trim()
          : String(raw).trim();

    if (field.required && !strVal) {
      errors[field.key] = `${field.label} is required for ${schema.display_name}.`;
      continue;
    }
    if (!strVal) continue;

    if (field.key === "phone_number" && !isValidPlaygroundIndianPhone(strVal)) {
      errors[field.key] = "Enter a valid Indian mobile number (+919876543210).";
    } else if (
      field.field_type === "email" &&
      !/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(strVal)
    ) {
      errors[field.key] = "Enter a valid email address.";
    } else if (field.field_type === "url" && !/^https?:\/\/\S+$/i.test(strVal)) {
      errors[field.key] = "URL must start with http:// or https://.";
    } else if (field.field_type === "number" && Number.isNaN(Number(strVal))) {
      errors[field.key] = "Enter a valid numeric value.";
    }
  }
  return errors;
}

export function resolveAgentByQueryParam(
  agents: Agent[],
  queryParam: string | null | undefined
): Agent | undefined {
  if (!agents.length) return undefined;
  const cleaned = (queryParam || "").trim().toLowerCase();
  if (!cleaned) return agents.find((a) => a.status === "active") ?? agents[0];

  const direct = agents.find((a) => a.id.toLowerCase() === cleaned);
  if (direct) return direct;

  const byAlias = agents.find((a) =>
    (a.aliases || []).some((alias) => alias.trim().toLowerCase() === cleaned)
  );
  if (byAlias) return byAlias;

  if (cleaned === "sara_pre_counselling" || cleaned === "pre_counselling") {
    const pre = agents.find(
      (a) =>
        a.id.toLowerCase() === "pre_admission" ||
        (a.aliases || []).some((al) => al.toLowerCase() === "sara_pre_admission")
    );
    if (pre) return pre;
  }

  return agents.find((a) => a.status === "active") ?? agents[0];
}

export function downsampleFloat32ToInt16Pcm(
  input: Float32Array,
  inputSampleRate: number,
  targetSampleRate = 16000
): Int16Array {
  if (!input.length || inputSampleRate <= 0 || targetSampleRate <= 0) {
    return new Int16Array(0);
  }
  if (inputSampleRate === targetSampleRate) {
    const direct = new Int16Array(input.length);
    for (let i = 0; i < input.length; i += 1) {
      const clamped = Math.max(-1, Math.min(1, input[i]));
      direct[i] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    }
    return direct;
  }

  const ratio = inputSampleRate / targetSampleRate;
  const outLength = Math.max(1, Math.floor(input.length / ratio));
  const out = new Int16Array(outLength);
  for (let i = 0; i < outLength; i += 1) {
    const srcPos = i * ratio;
    const idx = Math.floor(srcPos);
    const frac = srcPos - idx;
    const s0 = input[Math.min(idx, input.length - 1)];
    const s1 = input[Math.min(idx + 1, input.length - 1)];
    const interp = s0 + (s1 - s0) * frac;
    const clamped = Math.max(-1, Math.min(1, interp));
    out[i] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
  }
  return out;
}

export function int16ArrayFromPcmBytes(raw: ArrayBuffer | Uint8Array): Int16Array {
  const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
  const sampleCount = Math.floor(bytes.byteLength / 2);
  if (sampleCount <= 0) return new Int16Array(0);
  const view = new DataView(bytes.buffer, bytes.byteOffset, sampleCount * 2);
  const out = new Int16Array(sampleCount);
  for (let i = 0; i < sampleCount; i += 1) {
    out[i] = view.getInt16(i * 2, true);
  }
  return out;
}

export function int16ToFloat32(pcm: Int16Array): Float32Array {
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i += 1) {
    out[i] = pcm[i] < 0 ? pcm[i] / 32768 : pcm[i] / 32767;
  }
  return out;
}

export function computePcmRmsNormalized(pcm: Int16Array): number {
  if (!pcm.length) return 0;
  let sumSq = 0;
  for (let i = 0; i < pcm.length; i += 1) {
    const norm = pcm[i] / 32768;
    sumSq += norm * norm;
  }
  return Math.min(1, Math.sqrt(sumSq / pcm.length) * 3.2);
}

export function appendTranscriptTurn(
  prev: PlaygroundTranscriptItem[],
  incoming: PlaygroundTranscriptItem
): PlaygroundTranscriptItem[] {
  const text = (incoming.text || "").trim();
  if (!text) return prev;
  const idx = prev.findIndex((item) => item.id === incoming.id);
  if (idx >= 0) {
    const next = [...prev];
    next[idx] = { ...incoming, text };
    return next;
  }
  return [...prev, { ...incoming, text }];
}
