import type { AgentStudentSchema } from "@/types/platform";

export interface ParsedStudentRow {
  rowNumber: number;
  raw: Record<string, string>;
}

export interface StudentValidationRow {
  rowNumber: number;
  studentName: string;
  phoneNumber: string;
  email: string;
  course: string;
  university: string;
  qualification: string;
  status: "valid" | "warning" | "error";
  issues: string[];
  missingRequiredFields?: string[];
  agentData?: Record<string, unknown>;
  rawRow?: Record<string, string>;
}

export interface ParsedFilePreview {
  fileName: string;
  fileType: "csv" | "xlsx";
  headers: string[];
  rows: ParsedStudentRow[];
  notice: string | null;
}

function splitCsvLine(line: string): string[] {
  const result: string[] = [];
  let current = "";
  let inQuotes = false;

  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === "," && !inQuotes) {
      result.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  result.push(current.trim());
  return result;
}

export function parseCsvText(fileName: string, text: string): ParsedFilePreview {
  const lines = text
    .replace(/^\uFEFF/, "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  if (lines.length === 0) {
    return {
      fileName,
      fileType: "csv",
      headers: [],
      rows: [],
      notice: "Uploaded CSV file is empty.",
    };
  }

  const headers = splitCsvLine(lines[0]);
  const rows: ParsedStudentRow[] = lines.slice(1).map((line, index) => {
    const cols = splitCsvLine(line);
    const raw: Record<string, string> = {};
    headers.forEach((h, i) => {
      raw[h] = cols[i] ?? "";
    });
    return { rowNumber: index + 2, raw };
  });

  return {
    fileName,
    fileType: "csv",
    headers,
    rows,
    notice: null,
  };
}

// --- Real browser-native OOXML (.xlsx) ZIP + XML parser ---

async function inflateRawBytes(compressed: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("Browser DecompressionStream is unavailable to parse .xlsx binary data.");
  }
  const copy = new Uint8Array(compressed.byteLength);
  copy.set(compressed);
  const ds = new DecompressionStream("deflate-raw");
  const writer = ds.writable.getWriter();
  await writer.write(copy);
  await writer.close();
  const ab = await new Response(ds.readable).arrayBuffer();
  return new Uint8Array(ab);
}

async function extractZipEntries(buffer: ArrayBuffer): Promise<Map<string, Uint8Array>> {
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  const entries = new Map<string, Uint8Array>();

  // Locate End of Central Directory (0x06054b50) scanning from end
  let eocdOffset = -1;
  const minOffset = Math.max(0, bytes.length - 65557);
  for (let i = bytes.length - 22; i >= minOffset; i -= 1) {
    if (view.getUint32(i, true) === 0x06054b50) {
      eocdOffset = i;
      break;
    }
  }
  if (eocdOffset < 0) {
    throw new Error("Invalid .xlsx archive: ZIP End-of-Central-Directory record not found.");
  }

  const totalEntries = view.getUint16(eocdOffset + 10, true);
  let cdOffset = view.getUint32(eocdOffset + 16, true);
  const decoder = new TextDecoder("utf-8");

  for (let idx = 0; idx < totalEntries; idx += 1) {
    if (cdOffset + 46 > bytes.length || view.getUint32(cdOffset, true) !== 0x02014b50) {
      break;
    }
    const compressionMethod = view.getUint16(cdOffset + 10, true);
    const compressedSize = view.getUint32(cdOffset + 20, true);
    const fileNameLen = view.getUint16(cdOffset + 28, true);
    const extraLen = view.getUint16(cdOffset + 30, true);
    const commentLen = view.getUint16(cdOffset + 32, true);
    const localHeaderOffset = view.getUint32(cdOffset + 42, true);

    const fileName = decoder.decode(bytes.subarray(cdOffset + 46, cdOffset + 46 + fileNameLen));
    cdOffset += 46 + fileNameLen + extraLen + commentLen;

    if (fileName.endsWith("/")) continue;
    if (localHeaderOffset + 30 > bytes.length) continue;

    const lhNameLen = view.getUint16(localHeaderOffset + 26, true);
    const lhExtraLen = view.getUint16(localHeaderOffset + 28, true);
    const dataStart = localHeaderOffset + 30 + lhNameLen + lhExtraLen;
    const rawSlice = bytes.subarray(dataStart, dataStart + compressedSize);

    if (compressionMethod === 0) {
      entries.set(fileName, rawSlice);
    } else if (compressionMethod === 8) {
      entries.set(fileName, await inflateRawBytes(rawSlice));
    }
  }
  return entries;
}

function colRefToIndex(ref: string): number {
  const match = /^([A-Z]+)/i.exec(ref);
  if (!match) return 0;
  const letters = match[1].toUpperCase();
  let index = 0;
  for (let i = 0; i < letters.length; i += 1) {
    index = index * 26 + (letters.charCodeAt(i) - 64);
  }
  return index - 1;
}

export async function parseXlsxFile(file: File): Promise<ParsedFilePreview> {
  const buffer = await file.arrayBuffer();
  const entries = await extractZipEntries(buffer);
  const decoder = new TextDecoder("utf-8");
  const parser = new DOMParser();

  // Read shared strings table if present
  const sharedStrings: string[] = [];
  const ssBytes = entries.get("xl/sharedStrings.xml");
  if (ssBytes) {
    const ssDoc = parser.parseFromString(decoder.decode(ssBytes), "application/xml");
    const siNodes = Array.from(ssDoc.getElementsByTagName("si"));
    for (const si of siNodes) {
      const tNodes = Array.from(si.getElementsByTagName("t"));
      sharedStrings.push(tNodes.map((n) => n.textContent ?? "").join(""));
    }
  }

  // Pick first worksheet deterministically
  let sheetKey = "xl/worksheets/sheet1.xml";
  if (!entries.has(sheetKey)) {
    const candidates = Array.from(entries.keys())
      .filter((k) => k.startsWith("xl/worksheets/sheet") && k.endsWith(".xml"))
      .sort();
    if (candidates.length === 0) {
      throw new Error("XLSX workbook contains no readable worksheet XML.");
    }
    sheetKey = candidates[0];
  }

  const sheetBytes = entries.get(sheetKey);
  if (!sheetBytes) {
    throw new Error("Unable to locate worksheet data inside XLSX file.");
  }

  const sheetDoc = parser.parseFromString(decoder.decode(sheetBytes), "application/xml");
  const rowNodes = Array.from(sheetDoc.getElementsByTagName("row"));
  if (rowNodes.length === 0) {
    return {
      fileName: file.name,
      fileType: "xlsx",
      headers: [],
      rows: [],
      notice: "Uploaded XLSX worksheet is empty.",
    };
  }

  const matrix: string[][] = [];
  let maxCols = 0;

  for (const rNode of rowNodes) {
    const rowCells: string[] = [];
    const cellNodes = Array.from(rNode.getElementsByTagName("c"));
    let fallbackCol = 0;
    for (const cNode of cellNodes) {
      const refAttr = cNode.getAttribute("r");
      const colIdx = refAttr ? colRefToIndex(refAttr) : fallbackCol;
      fallbackCol = colIdx + 1;
      const cellType = cNode.getAttribute("t") || "";
      let val = "";
      if (cellType === "s") {
        const vText = cNode.getElementsByTagName("v")[0]?.textContent ?? "";
        const idx = Number.parseInt(vText, 10);
        val = Number.isFinite(idx) && sharedStrings[idx] !== undefined ? sharedStrings[idx] : "";
      } else if (cellType === "inlineStr") {
        const tNodes = Array.from(cNode.getElementsByTagName("t"));
        val = tNodes.map((n) => n.textContent ?? "").join("");
      } else {
        val = cNode.getElementsByTagName("v")[0]?.textContent ?? "";
      }
      rowCells[colIdx] = val.trim();
      if (colIdx + 1 > maxCols) maxCols = colIdx + 1;
    }
    matrix.push(rowCells);
  }

  const rawHeaders = matrix[0] ?? [];
  const headers: string[] = [];
  for (let i = 0; i < Math.max(maxCols, rawHeaders.length); i += 1) {
    const h = (rawHeaders[i] ?? "").trim();
    if (h) headers[i] = h;
  }
  const activeHeaders = headers.filter(Boolean);
  if (activeHeaders.length === 0) {
    throw new Error("XLSX worksheet header row is empty.");
  }

  const rows: ParsedStudentRow[] = [];
  for (let r = 1; r < matrix.length; r += 1) {
    const rowArr = matrix[r] ?? [];
    const raw: Record<string, string> = {};
    let hasValue = false;
    headers.forEach((h, cIdx) => {
      if (!h) return;
      const cell = (rowArr[cIdx] ?? "").trim();
      if (cell) hasValue = true;
      raw[h] = cell;
    });
    if (hasValue) {
      rows.push({ rowNumber: r + 1, raw });
    }
  }

  return {
    fileName: file.name,
    fileType: "xlsx",
    headers: activeHeaders,
    rows,
    notice: null,
  };
}

export async function parseStudentSpreadsheetFile(file: File): Promise<ParsedFilePreview> {
  const lower = file.name.toLowerCase();
  if (lower.endsWith(".csv")) {
    const text = await file.text();
    return parseCsvText(file.name, text);
  }
  if (lower.endsWith(".xlsx")) {
    return parseXlsxFile(file);
  }
  if (lower.endsWith(".xls")) {
    throw new Error(
      "Legacy binary .xls format is not supported in browser. Please save as .xlsx or .csv."
    );
  }
  throw new Error("Unsupported file type. Please select a .csv or .xlsx file.");
}

export function buildCsvFileFromRows(
  headers: string[],
  rows: ParsedStudentRow[],
  fileName: string
): File {
  const escapeCell = (val: string) => {
    if (/[",\r\n]/.test(val)) {
      return `"${val.replace(/"/g, '""')}"`;
    }
    return val;
  };
  const headerLine = headers.map(escapeCell).join(",");
  const dataLines = rows.map((r) =>
    headers.map((h) => escapeCell(String(r.raw[h] ?? ""))).join(",")
  );
  const content = [headerLine, ...dataLines].join("\n");
  const baseName = fileName.replace(/\.(xlsx|csv)$/i, "");
  return new File([content], `${baseName}_corrected.csv`, { type: "text/csv" });
}

export function normalizeIndianPhone(phone: string): string {
  return phone.replace(/[\s\-()]/g, "");
}

export function isValidIndianPhone(phone: string): boolean {
  const cleaned = normalizeIndianPhone(phone);
  return /^(?:\+91|91|0)?[6-9]\d{9}$/.test(cleaned);
}

export function validateMappedRows(
  rows: ParsedStudentRow[],
  columnMap: {
    nameCol: string;
    phoneCol: string;
    emailCol: string;
    courseCol: string;
    universityCol: string;
    qualificationCol: string;
  },
  existingPhones: Set<string> = new Set()
): StudentValidationRow[] {
  const seenInUpload = new Set<string>();

  return rows.map((row) => {
    const studentName = (row.raw[columnMap.nameCol] ?? "").trim();
    const phoneNumber = (row.raw[columnMap.phoneCol] ?? "").trim();
    const email = (row.raw[columnMap.emailCol] ?? "").trim();
    const course = (row.raw[columnMap.courseCol] ?? "").trim();
    const university = (row.raw[columnMap.universityCol] ?? "").trim();
    const qualification = (row.raw[columnMap.qualificationCol] ?? "").trim();

    const issues: string[] = [];
    let status: "valid" | "warning" | "error" = "valid";

    if (!studentName) {
      issues.push("Missing required student name");
      status = "error";
    }
    if (!phoneNumber || !isValidIndianPhone(phoneNumber)) {
      issues.push("Invalid or missing Indian mobile number");
      status = "error";
    } else {
      const normalized = normalizeIndianPhone(phoneNumber).slice(-10);
      if (seenInUpload.has(normalized)) {
        issues.push("Duplicate phone number within uploaded file");
        if (status === "valid") status = "warning";
      } else if (existingPhones.has(normalized)) {
        issues.push("Phone number already exists in Student Data");
        if (status === "valid") status = "warning";
      }
      seenInUpload.add(normalized);
    }

    if (email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
      issues.push("Malformed email format");
      if (status === "valid") status = "warning";
    }

    return {
      rowNumber: row.rowNumber,
      studentName: studentName || "(Missing)",
      phoneNumber: phoneNumber || "(Missing)",
      email,
      course,
      university,
      qualification,
      status,
      issues,
      rawRow: row.raw,
    };
  });
}

export const SAMPLE_CSV_CONTENT = `student_name,phone_number,email,course_name,university_name,qualification
Aarav Sharma,+91-9876543210,aarav.demo@example.invalid,Online MBA,Amity University Online,B.Com
Vikram Patel,+91-9822334455,vikram.demo@example.invalid,Online B.Tech,College Vidya Partner Pool,Diploma Mechanical
Priya Nair,98111,priya.badphone@example.invalid,Online B.Tech,,Diploma Electrical
Aarav Sharma,+91-9876543210,aarav.dup@example.invalid,Online MBA,Amity University Online,B.Com`;

export function getSampleCsvForAgent(agentKey: string): string {
  if (agentKey === "sara_post_admission") {
    return `student_name,phone_number,university_name,program_name,assigned_mentor_name,mentor_is_verified,specialization,documents_known,pending_documents
Aarav Sharma,+91-9876543210,Amity University Online,Online MBA,Rohan Verma,true,Finance,true,"10th Marksheet, DEB ID / ABC ID"
Neha Gupta,+91-9822334411,Jain University Online,Online MCA,,false,Cloud Computing,false,
Bad Phone,98111,Amity University Online,Online MBA,Rohan Verma,false,,,`;
  }
  if (agentKey === "btech_qualification") {
    return `student_name,phone_number,diploma_completed,specialization,currently_working,work_experience_years,preferred_callback_time,telegram_invite_link
Vikram Patel,+91-9822334455,yes,Mechanical,yes,2.5,Tomorrow 5:00 PM,https://t.me/+sample_invite
Ankit Verma,+91-9833445566,yes,Electrical,no,0,Saturday 11:00 AM,
Bad Phone,98111,yes,Civil,yes,1,,`;
  }
  if (agentKey === "sara_creator_club") {
    return `student_name,phone_number,course_name,university_name,creator_club_eligible,email
Riya Nair,+91-9844556677,Online MBA,Manipal University Jaipur Online,,riya.demo@example.invalid
Kabir Sen,+91-9855667788,Online BBA,Jain University Online,false,kabir.demo@example.invalid`;
  }
  return `student_name,phone_number,course_name,qualification,preferred_university,admission_timeline,email
Ananya Das,+91-9866778899,Online MBA,Graduation (BA / B.Sc / B.Com / BBA / BCA / B.Tech),Amity University Online,Immediate / This Intake,ananya@example.invalid
Missing Course,+91-9877889900,,12th Pass,Jain University Online,Within 1 Month,`;
}

function normHeaderKey(val: string): string {
  return val
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
}

export function autoMapHeadersToAgentSchema(
  headers: string[],
  schema: AgentStudentSchema
): Record<string, string> {
  const lookup = new Map<string, string>();
  for (const h of headers) {
    const k = normHeaderKey(h);
    if (k && !lookup.has(k)) lookup.set(k, h);
  }
  const mapping: Record<string, string> = {};
  for (const f of schema.fields) {
    const candidates = [f.key, f.label, ...(f.aliases || [])];
    if (f.key === "program_name") candidates.push("course", "course_name");
    if (f.key === "university_name") candidates.push("university");
    if (f.key === "preferred_university") candidates.push("university", "university_name");
    if (f.key === "specialization") candidates.push("diploma_specialization", "branch");
    if (f.key === "documents_known") candidates.push("documents_status_known");
    if (f.key === "assigned_mentor_name") candidates.push("mentor_name", "mentor");

    for (const c of candidates) {
      const hit = lookup.get(normHeaderKey(c));
      if (hit) {
        mapping[f.key] = hit;
        break;
      }
    }
  }
  return mapping;
}

export function validateAgentMappedRows(
  rows: ParsedStudentRow[],
  schema: AgentStudentSchema,
  columnMap: Record<string, string>,
  existingPhones: Set<string> = new Set()
): StudentValidationRow[] {
  const seenInUpload = new Set<string>();

  return rows.map((row) => {
    const issues: string[] = [];
    const missingRequiredFields: string[] = [];
    const agentData: Record<string, unknown> = {};
    let status: "valid" | "warning" | "error" = "valid";

    for (const field of schema.fields) {
      const mappedHeader = columnMap[field.key];
      let rawText = mappedHeader ? (row.raw[mappedHeader] ?? "").trim() : "";
      if (!rawText && field.key in row.raw) {
        rawText = (row.raw[field.key] ?? "").trim();
      }
      if (!rawText && field.aliases) {
        for (const alias of field.aliases) {
          if (alias in row.raw && (row.raw[alias] ?? "").trim() !== "") {
            rawText = (row.raw[alias] ?? "").trim();
            break;
          }
        }
      }

      if (!rawText) {
        if (field.field_type === "boolean") {
          agentData[field.key] = field.default_value ?? (field.nullable ? null : false);
        }
        if (field.required) {
          missingRequiredFields.push(field.key);
          issues.push(`Missing required ${field.label}`);
          status = "error";
        }
        continue;
      }

      if (field.field_type === "boolean") {
        const lower = rawText.toLowerCase();
        if (["true", "yes", "1", "y", "haan"].includes(lower)) {
          agentData[field.key] = true;
        } else if (["false", "no", "0", "n", "nahi"].includes(lower)) {
          agentData[field.key] = false;
        } else if (["unknown", "null", "na", "n/a"].includes(lower)) {
          agentData[field.key] = field.nullable ? null : Boolean(field.default_value);
        } else {
          issues.push(`${field.label} must be Yes/No/True/False`);
          status = "error";
        }
      } else if (field.field_type === "number") {
        const num = Number(rawText);
        if (Number.isNaN(num) || num < 0 || num > 70) {
          issues.push(`${field.label} must be a valid number between 0 and 70`);
          status = "error";
        } else {
          agentData[field.key] = num;
        }
      } else if (field.field_type === "multi_select") {
        agentData[field.key] = rawText
          .split(/[,;|]/)
          .map((s) => s.trim())
          .filter(Boolean);
      } else if (field.field_type === "url") {
        if (!/^https?:\/\/\S+$/i.test(rawText)) {
          issues.push(`${field.label} must start with http:// or https://`);
          status = "error";
        } else {
          agentData[field.key] = rawText;
        }
      } else if (field.field_type === "email") {
        if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(rawText)) {
          issues.push(`${field.label} format invalid`);
          status = "error";
        } else {
          agentData[field.key] = rawText.toLowerCase();
        }
      } else {
        agentData[field.key] = rawText;
      }
    }

    const studentName = String(agentData.student_name || "").trim();
    const phoneNumber = String(agentData.phone_number || "").trim();
    if (phoneNumber) {
      if (!isValidIndianPhone(phoneNumber)) {
        issues.push("Invalid Indian mobile number");
        status = "error";
      } else {
        const normalized = normalizeIndianPhone(phoneNumber).slice(-10);
        if (seenInUpload.has(normalized)) {
          issues.push("Duplicate phone number within file");
          if (status === "valid") status = "warning";
        } else if (existingPhones.has(normalized)) {
          issues.push("Phone number already exists in database");
          if (status === "valid") status = "warning";
        }
        seenInUpload.add(normalized);
      }
    }

    return {
      rowNumber: row.rowNumber,
      studentName: studentName || "(Missing)",
      phoneNumber: phoneNumber || "(Missing)",
      email: String(agentData.email || ""),
      course: String(agentData.program_name || agentData.course_name || ""),
      university: String(
        agentData.university_name || agentData.preferred_university || ""
      ),
      qualification: String(agentData.qualification || ""),
      status,
      issues,
      missingRequiredFields,
      agentData,
      rawRow: row.raw,
    };
  });
}
