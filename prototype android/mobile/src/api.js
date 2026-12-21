const API_URL = (process.env.EXPO_PUBLIC_API_URL || "https://tb-cought.duckdns.org").replace(/\/$/, "");
const TIMEOUT_MS = 30000;

function ambilEkstensi(uri) {
  const bersih = uri.split("?")[0].split("#")[0];
  const segmen = bersih.split("/").pop() || "";
  const bagian = segmen.includes(".") ? segmen.split(".").pop().toLowerCase() : "";
  return /^[a-z0-9]{2,5}$/.test(bagian) ? bagian : "m4a";
}

function ekstrakPesanError(json, res) {
  const detail = json?.detail;
  const detailMsg =
    typeof detail === "string"
      ? detail
      : Array.isArray(detail)
        ? detail[0]?.msg
        : detail?.message;
  return (
    detailMsg ||
    json?.error?.message ||
    json?.message ||
    (res.ok ? "Respons server tidak valid." : `Gagal memproses triase (HTTP ${res.status}).`)
  );
}

export async function kirimTriase(audioUri, gejala) {
  if (!audioUri) throw new Error("Rekaman audio batuk belum ada.");

  const form = new FormData();
  const ext = ambilEkstensi(audioUri);
  const mime = ext === "m4a" ? "audio/mp4" : `audio/${ext}`;
  form.append("audio", { uri: audioUri, name: `batuk.${ext}`, type: mime });
  Object.entries(gejala).forEach(([k, v]) => form.append(k, String(v)));

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(`${API_URL}/api/v1/triage`, {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
    const text = await res.text();
    let json = null;
    try {
      json = text ? JSON.parse(text) : null;
    } catch {
      json = null;
    }
    if (!res.ok || json?.status !== "success") {
      throw new Error(ekstrakPesanError(json, res));
    }
    return json.data;
  } catch (e) {
    if (e?.name === "AbortError") {
      throw new Error("Waktu koneksi habis. Periksa jaringan lalu coba lagi.");
    }
    throw e;
  } finally {
    clearTimeout(timer);
  }
}
