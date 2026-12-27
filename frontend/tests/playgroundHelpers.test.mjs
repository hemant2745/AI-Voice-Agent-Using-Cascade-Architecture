import assert from "node:assert/strict";
import test from "node:test";
import {
  appendTranscriptTurn,
  buildSampleValuesForSchema,
  computePcmRmsNormalized,
  derivePlaygroundWebSocketUrl,
  downsampleFloat32ToInt16Pcm,
  int16ArrayFromPcmBytes,
  int16ToFloat32,
  mergeStudentValuesOnAgentSwitch,
  resolveAgentByQueryParam,
  validatePlaygroundStudentValues,
} from "../src/lib/playgroundHelpers.ts";

test("derivePlaygroundWebSocketUrl handles relative, http/https, and wss targets", () => {
  assert.equal(
    derivePlaygroundWebSocketUrl(
      "https://cascadevoiceai.duckdns.org",
      "/ws/playground/sessions/pg-1?token=abc"
    ),
    "wss://cascadevoiceai.duckdns.org/ws/playground/sessions/pg-1?token=abc"
  );
  assert.equal(
    derivePlaygroundWebSocketUrl(
      "https://cascadevoiceai.duckdns.org",
      "ws://cascadevoiceai.duckdns.org/ws/playground/sessions/pg-1?token=abc"
    ),
    "wss://cascadevoiceai.duckdns.org/ws/playground/sessions/pg-1?token=abc"
  );
  assert.equal(
    derivePlaygroundWebSocketUrl(
      "http://localhost:8000",
      "ws://localhost:8000/ws/playground/sessions/pg-1?token=abc"
    ),
    "ws://localhost:8000/ws/playground/sessions/pg-1?token=abc"
  );
});

test("validatePlaygroundStudentValues validates required fields, phones, and URLs", () => {
  const creatorSchema = {
    agent_key: "sara_creator_club",
    display_name: "Sara — Creator Club",
    schema_version: "2026.12.1",
    description: "",
    required_fields: ["student_name", "phone_number", "university_name", "course_name"],
    optional_fields: ["telegram_invite_link"],
    fields: [
      {
        key: "student_name",
        label: "Student Name",
        field_type: "text",
        required: true,
        group: "Core",
        placeholder: "",
        help_text: "",
        default_value: "",
        nullable: false,
        sensitive: false,
        never_speak_tts: false,
        allow_custom: false,
        options: [],
        aliases: [],
        show_in_table: true,
      },
      {
        key: "phone_number",
        label: "Phone Number",
        field_type: "phone",
        required: true,
        group: "Core",
        placeholder: "",
        help_text: "",
        default_value: "",
        nullable: false,
        sensitive: false,
        never_speak_tts: false,
        allow_custom: false,
        options: [],
        aliases: [],
        show_in_table: true,
      },
      {
        key: "university_name",
        label: "University",
        field_type: "text",
        required: true,
        group: "Academic",
        placeholder: "",
        help_text: "",
        default_value: "",
        nullable: false,
        sensitive: false,
        never_speak_tts: false,
        allow_custom: false,
        options: [],
        aliases: [],
        show_in_table: true,
      },
      {
        key: "course_name",
        label: "Course",
        field_type: "text",
        required: true,
        group: "Academic",
        placeholder: "",
        help_text: "",
        default_value: "",
        nullable: false,
        sensitive: false,
        never_speak_tts: false,
        allow_custom: false,
        options: [],
        aliases: [],
        show_in_table: true,
      },
      {
        key: "telegram_invite_link",
        label: "Telegram Link",
        field_type: "url",
        required: false,
        group: "Club",
        placeholder: "",
        help_text: "",
        default_value: "",
        nullable: true,
        sensitive: true,
        never_speak_tts: true,
        allow_custom: false,
        options: [],
        aliases: [],
        show_in_table: false,
      },
    ],
  };

  const invalid = validatePlaygroundStudentValues(creatorSchema, {
    student_name: "",
    phone_number: "123",
    telegram_invite_link: "not-a-url",
  });
  assert.ok(invalid.student_name);
  assert.ok(invalid.phone_number);
  assert.ok(invalid.university_name);
  assert.ok(invalid.course_name);
  assert.ok(invalid.telegram_invite_link);

  const sample = buildSampleValuesForSchema(creatorSchema);
  const validErrs = validatePlaygroundStudentValues(creatorSchema, sample);
  assert.deepEqual(validErrs, {});
});

test("resolveAgentByQueryParam and mergeStudentValuesOnAgentSwitch preserve shared context", () => {
  const agents = [
    { id: "sara_post_admission", aliases: ["sara"], status: "active" },
    { id: "pre_admission", aliases: ["sara_pre_admission"], status: "active" },
  ];
  assert.equal(resolveAgentByQueryParam(agents, "sara_pre_admission")?.id, "pre_admission");
  assert.equal(resolveAgentByQueryParam(agents, "sara_pre_counselling")?.id, "pre_admission");

  const nextSchema = {
    agent_key: "pre_admission",
    display_name: "Pre-Admission",
    schema_version: "1",
    description: "",
    required_fields: [],
    optional_fields: [],
    fields: [
      { key: "student_name", aliases: [], field_type: "text" },
      { key: "preferred_university", aliases: ["university_name"], field_type: "text" },
      { key: "program_name", aliases: ["course_name"], field_type: "text" },
    ],
  };
  const merged = mergeStudentValuesOnAgentSwitch(nextSchema, {
    student_name: "Aarav Sharma",
    university_name: "Amity University Online",
    course_name: "Online MBA",
  });
  assert.equal(merged.student_name, "Aarav Sharma");
  assert.equal(merged.preferred_university, "Amity University Online");
  assert.equal(merged.program_name, "Online MBA");
});

test("PCM audio resampling, Int16 decoding, RMS meter, and transcript accumulation", () => {
  const float48k = new Float32Array(480);
  for (let i = 0; i < float48k.length; i += 1) {
    float48k[i] = Math.sin((2 * Math.PI * i) / 48) * 0.5;
  }
  const pcm16k = downsampleFloat32ToInt16Pcm(float48k, 48000, 16000);
  assert.equal(pcm16k.length, 160);
  assert.ok(computePcmRmsNormalized(pcm16k) > 0.1);

  const bytes = new Uint8Array(pcm16k.buffer);
  const decoded = int16ArrayFromPcmBytes(bytes);
  assert.equal(decoded.length, 160);
  const roundTripFloat = int16ToFloat32(decoded);
  assert.equal(roundTripFloat.length, 160);

  let transcript = appendTranscriptTurn([], {
    id: "pg-1-sara",
    turnNumber: 1,
    speaker: "sara",
    text: "Namaste Aarav",
    workflowStage: "GREETING",
    responseSource: "greeting",
    interrupted: false,
    privacyBlocked: false,
    timestampMs: 1000,
  });
  assert.equal(transcript.length, 1);
  transcript = appendTranscriptTurn(transcript, {
    id: "pg-1-sara",
    turnNumber: 1,
    speaker: "sara",
    text: "Namaste Aarav ji",
    workflowStage: "GREETING",
    responseSource: "greeting",
    interrupted: false,
    privacyBlocked: false,
    timestampMs: 1001,
  });
  assert.equal(transcript.length, 1);
  assert.equal(transcript[0].text, "Namaste Aarav ji");
});
