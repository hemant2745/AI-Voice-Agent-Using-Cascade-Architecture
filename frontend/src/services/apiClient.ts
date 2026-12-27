const rawApiBaseUrl = (process.env.NEXT_PUBLIC_API_BASE_URL || "").trim();
const isDevelopmentEnv = process.env.NODE_ENV === "development";

export const API_BASE_URL = (
  rawApiBaseUrl || (isDevelopmentEnv ? "http://localhost:8000" : "")
).replace(/\/$/, "");

export const API_CONFIGURED = API_BASE_URL.length > 0;

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
    this.detail = detail;
  }
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit & { timeoutMs?: number } = {}
): Promise<T> {
  const { timeoutMs = 8000, headers, ...rest } = options;
  if (!API_BASE_URL) {
    throw new ApiError(
      0,
      "NEXT_PUBLIC_API_BASE_URL is not configured for this build. Set it to your FastAPI HTTPS origin and rebuild."
    );
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  const isFormData = typeof FormData !== "undefined" && rest.body instanceof FormData;

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...rest,
      signal: controller.signal,
      headers: {
        ...(isFormData ? {} : { "Content-Type": "application/json" }),
        ...(headers || {}),
      },
    });

    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const body = (await response.json()) as { detail?: unknown; message?: string };
        if (typeof body.detail === "string") detail = body.detail;
        else if (body.message) detail = body.message;
        else if (body.detail) detail = JSON.stringify(body.detail);
      } catch {
        // Keep status message
      }
      throw new ApiError(response.status, detail);
    }

    if (response.status === 204) {
      return undefined as T;
    }
    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof Error && err.name === "AbortError") {
      throw new ApiError(408, `Request timed out after ${timeoutMs}ms (${path}).`);
    }
    throw new ApiError(
      0,
      err instanceof Error ? err.message : "Network error communicating with backend API."
    );
  } finally {
    clearTimeout(timer);
  }
}
