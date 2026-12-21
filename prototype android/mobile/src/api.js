const API_URL = (process.env.EXPO_PUBLIC_API_URL || "https://tb-cought.duckdns.org").replace(/\/$/, "");
const TIMEOUT_MS = 30000;
const MIME_MAP = {
  m4a: "audio/mp4",
  wav: "audio/wav",
  mp3: "audio/mpeg",
  aac: "audio/aac",
  ogg: "audio/ogg",
  "3gp": "audio/3gpp",
  webm: "audio/webm",
};

function ambilEkstensi(uri) {
  const bersih = String(uri || "").split(/[?#]/)[0];
  const bagian = bersih.split(".").pop()?.toLowerCase();
  return bagian && bagian in MIME_MAP ? bagian : "m4a";
}

function ekstrakPesanError(json, status) {
  if (typeof json?.detail === "string") return json.detail;
  if (Array.isArray(json?.detail) && json.detail[0]?.msg) return json.detail[0].msg;
  return json?.detail?.message || json?.error?.message || json?.message || `Gagal memproses (HTTP ${status}).`;
}

async function fetchJson(url, options) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(url, { ...options, signal: ctrl.signal });
    const text = await res.text();
    let json = null;
    try {
      json = text ? JSON.parse(text) : null;
    } catch {
      json = null;
    }
    if (!res.ok || json?.status !== "success") {
      throw new Error(ekstrakPesanError(json, res.status));
    }
    return json.data;
  } catch (err) {
    if (err?.name === "AbortError") {
      throw new Error("Waktu koneksi habis. Periksa jaringan lalu coba lagi.");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

function formAudio(audioUri) {
  const ext = ambilEkstensi(audioUri);
  const form = new FormData();
  form.append("audio", { uri: audioUri, name: `batuk.${ext}`, type: MIME_MAP[ext] });
  return form;
}

export async function cekAudio(audioUri) {
  if (!audioUri) throw new Error("Rekaman audio batuk belum ada.");
  return fetchJson(`${API_URL}/api/v1/audio-check`, { method: "POST", body: formAudio(audioUri) });
}

export async function kirimFusi(audioHasil, gejala) {
  return fetchJson(`${API_URL}/api/v1/triage-fusi`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...audioHasil, ...gejala }),
  });
}

export async function kirimTriase(audioUri, gejala) {
  if (!audioUri) throw new Error("Rekaman audio batuk belum ada.");
  const form = formAudio(audioUri);
  Object.entries(gejala).forEach(([k, v]) => form.append(k, String(v)));
  return fetchJson(`${API_URL}/api/v1/triage`, { method: "POST", body: form });
}
