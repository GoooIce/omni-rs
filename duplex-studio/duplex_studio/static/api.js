/** Thin JSON/multipart REST API client for Duplex Studio. */

async function request(url, opts = {}) {
  const res = await fetch(url, opts);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { error: text || `HTTP ${res.status}` };
  }
  if (!res.ok) {
    const err = new Error(data.error || `请求失败 (${res.status})`);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

export const api = {
  getProject: () => request("/api/project"),
  listRecordings: () => request("/api/recordings"),
  getRecording: (id) => request(`/api/recordings/${encodeURIComponent(id)}`),
  getRecordingPeaks: (id, bins = 1000) =>
    request(`/api/recordings/${encodeURIComponent(id)}/peaks?bins=${bins}`),
  patchRecording: (id, body) =>
    request(`/api/recordings/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  deleteRecording: (id, deleteClips = false) =>
    request(`/api/recordings/${encodeURIComponent(id)}?delete_clips=${deleteClips}`, {
      method: "DELETE",
    }),
  importRecordingJson: (body) =>
    request("/api/recordings/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  importRecordingForm: (formData) =>
    request("/api/recordings/import", {
      method: "POST",
      body: formData,
    }),
  createClipFromRecording: (recId, body) =>
    request(`/api/recordings/${encodeURIComponent(recId)}/clips`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  listClips: () => request("/api/clips"),
  getClip: (id) => request(`/api/clips/${encodeURIComponent(id)}`),
  saveClip: (id, clipObj, { actor = "human", reason = "edit", recordRevision = true } = {}) =>
    request(`/api/clips/${encodeURIComponent(id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...clipObj,
        _actor: actor,
        _reason: reason,
        _record_revision: Boolean(recordRevision),
      }),
    }),
  setClipIgnored: (id, ignored) =>
    request(`/api/clips/${encodeURIComponent(id)}/ignore`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ignored: Boolean(ignored) }),
    }),
  listClipRevisions: (id) => request(`/api/clips/${encodeURIComponent(id)}/revisions`),
  restoreClipRevision: (id, revId) =>
    request(`/api/clips/${encodeURIComponent(id)}/revisions/${encodeURIComponent(revId)}/restore`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }),
  deleteClip: (id) =>
    request(`/api/clips/${encodeURIComponent(id)}`, { method: "DELETE" }),
  getClipPeaks: (id, bins = 1400) =>
    request(`/api/clips/${encodeURIComponent(id)}/peaks?bins=${bins}`),
  quickFixClip: (id, body) =>
    request(`/api/clips/${encodeURIComponent(id)}/quick-fix`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  preannotateClip: (id, body) =>
    request(`/api/clips/${encodeURIComponent(id)}/preannotate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  overrideSpanJson: (clipId, spanId, body) =>
    request(`/api/clips/${encodeURIComponent(clipId)}/spans/${encodeURIComponent(spanId)}/override`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  overrideSpanFile: (clipId, spanId, formData) =>
    request(`/api/clips/${encodeURIComponent(clipId)}/spans/${encodeURIComponent(spanId)}/override`, {
      method: "POST",
      body: formData,
    }),
  runCodecDiagnostic: (clipId) =>
    request(`/api/clips/${encodeURIComponent(clipId)}/codec-diagnostic`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }),
  getD1Status: () => request("/api/d1/status"),
  scoreClipD1: (clipId, body = { force: true, include_audio: true }) =>
    request(`/api/clips/${encodeURIComponent(clipId)}/d1-score`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  transcribeSpan: (clipId, spanId) =>
    request(`/api/clips/${encodeURIComponent(clipId)}/spans/${encodeURIComponent(spanId)}/transcribe`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }),
  importRollout: (clipId, body) =>
    request(`/api/clips/${encodeURIComponent(clipId)}/import-rollout`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  scanDirectory: (directory) =>
    request("/api/recordings/scan-dir", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ directory }),
    }),

  listJobs: (limit = 30) => request(`/api/jobs?limit=${limit}`),
  getJob: (jobId) => request(`/api/jobs/${encodeURIComponent(jobId)}`),
  cancelJob: (jobId) =>
    request(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }),
  startPreannotateJob: (body) =>
    request("/api/jobs/preannotate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  startImportDirJob: (body) =>
    request("/api/jobs/import-dir", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  startCodecDiagJob: (clipIds) =>
    request("/api/jobs/codec-diagnostic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clip_ids: clipIds }),
    }),
  startD1ScoreJob: (body = {}) =>
    request("/api/jobs/d1-score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  getStreamStatus: (url = "") =>
    request(url ? `/api/stream/status?url=${encodeURIComponent(url)}` : "/api/stream/status"),
  saveStreamConfig: (streamUrl) =>
    request("/api/stream/config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stream_url: streamUrl }),
    }),
  clearStreamCache: () =>
    request("/api/stream/cache/clear", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }),
  getStreamCatalog: (params = {}) => {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    }
    return request(`/api/stream/catalog?${qs.toString()}`);
  },
  streamLoadItem: (body) =>
    request("/api/stream/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  startStreamLoadJob: (body = {}) =>
    request("/api/jobs/stream-load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  startExportJob: (body) =>
    request("/api/jobs/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  getDashboard: () => request("/api/dashboard"),
  getGuidelines: () => request("/api/guidelines"),
  saveGuidelines: (content) =>
    request("/api/guidelines", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content }),
    }),
  getReviewQueue: (mode = "pending", family = "all") =>
    request(`/api/queue?mode=${encodeURIComponent(mode)}&family=${encodeURIComponent(family)}`),

  previewSplits: (includeDrafts = false) =>
    request(`/api/splits/preview?include_drafts=${includeDrafts}`),
  exportDataset: (body) =>
    request("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
};
