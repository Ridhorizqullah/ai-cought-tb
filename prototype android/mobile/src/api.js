const API_URL = (process.env.EXPO_PUBLIC_API_URL || "http://10.0.2.2:8000").replace(/\/$/, "");

export async function kirimTriase(audioUri, gejala) {
  if (!audioUri) throw new Error("Rekaman audio batuk belum ada.");

  const form = new FormData();
  const ext = audioUri.split(".").pop()?.toLowerCase() || "m4a";
  form.append("audio", { uri: audioUri, name: `batuk.${ext}`, type: `audio/${ext}` });
  Object.entries(gejala).forEach(([k, v]) => form.append(k, String(v)));

  const res = await fetch(`${API_URL}/api/v1/triage`, { method: "POST", body: form });
  const json = await res.json();
  if (!res.ok || json.status !== "success") {
    const msg = json?.detail?.message || json?.error?.message || "Gagal memproses triase.";
    throw new Error(msg);
  }
  return json.data;
}
