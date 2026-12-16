/**
 * Same-origin REST client for boe-study-agent /api/v1/* endpoints.
 */

async function request(path, options = {}) {
  const resp = await fetch(path, options);
  const contentType = resp.headers.get("content-type") || "";
  const isJson = contentType.includes("application/json");
  const body = isJson ? await resp.json() : await resp.text();
  if (!resp.ok) {
    const detail =
      isJson && body && typeof body === "object" && body.detail
        ? String(body.detail)
        : `Error HTTP ${resp.status}`;
    throw new Error(detail);
  }
  return body;
}

export const api = {
  getHealth: () => request("/api/v1/health"),
  getMermaid: () => request("/api/v1/graph/mermaid"),

  // Legal Tutor
  tutorChat: (payload) =>
    request("/api/v1/tutor/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getThreadHistory: (threadId) =>
    request(`/api/v1/threads/${encodeURIComponent(threadId)}/history`),

  // Exam Simulator & Supuesto Práctico
  createExamSession: (payload) =>
    request("/api/v1/exam/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listExamSessions: (limit = 15) => request(`/api/v1/exam/sessions?limit=${limit}`),
  getExamSession: (sessionId) => request(`/api/v1/exam/sessions/${sessionId}`),
  answerExamQuestion: (sessionId, payload) =>
    request(`/api/v1/exam/sessions/${sessionId}/answer`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  submitExamSession: (sessionId, answers) =>
    request(`/api/v1/exam/sessions/${sessionId}/submit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ answers }),
    }),

  // Progress & Weak-Spot Review
  getProgressSummary: () => request("/api/v1/progress/summary"),
  getWeakSpots: (params = {}) => {
    const qs = new URLSearchParams();
    if (params.block) qs.set("block", params.block);
    if (params.lawCode) qs.set("law_code", params.lawCode);
    qs.set("limit", String(params.limit || 20));
    return request(`/api/v1/progress/weak-spots?${qs.toString()}`);
  },
  createReviewSession: (payload) =>
    request("/api/v1/review/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  // Corpus & Ingestion Jobs
  getCorpusStats: () => request("/api/v1/corpus/stats"),
  listDocuments: (params = {}) => {
    const qs = new URLSearchParams();
    if (params.block) qs.set("block", params.block);
    if (params.sourceType) qs.set("source_type", params.sourceType);
    if (params.includeHistorical) qs.set("include_historical", "true");
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request(`/api/v1/corpus/documents${suffix}`);
  },
  ingestLocalPath: (payload) =>
    request("/api/v1/corpus/ingest/path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  ingestUpload: (formData) =>
    request("/api/v1/corpus/ingest/upload", {
      method: "POST",
      body: formData,
    }),
  listJobs: (limit = 15) => request(`/api/v1/corpus/jobs?limit=${limit}`),
  getJob: (jobId) => request(`/api/v1/corpus/jobs/${jobId}`),
};
