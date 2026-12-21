export const WARNA = {
  ice: "#EEF4FB",
  white: "#FFFFFF",
  indigo: "#4E43D6",
  indigoCard: "#5E54E6",
  cyan: "#00C2FF",
  ink: "#0F172A",
  muted: "#64748B",
  border: "#D8E3F0",
};

export const ZONA_STYLE = {
  hijau: { bg: "#DCFCE7", fg: "#15803D", label: "ZONA HIJAU — Risiko Rendah" },
  kuning: { bg: "#FEF3C7", fg: "#B45309", label: "ZONA KUNING — Perlu Rekam Ulang / Konsultasi" },
  merah: { bg: "#FEE2E2", fg: "#B91C1C", label: "ZONA MERAH — Prioritas Rujuk BTA/GeneXpert" },
};

// Urutan dan nama field wajib sama dengan KOLOM_GEJALA di backend
export const GEJALA_BINER = [
  { key: "cough_productive", label: "Batuk berdahak" },
  { key: "haemoptysis", label: "Batuk berdarah" },
  { key: "chestpain", label: "Nyeri dada" },
  { key: "shortbreath", label: "Sesak napas" },
  { key: "fever", label: "Demam" },
  { key: "ngtsweats", label: "Keringat malam" },
  { key: "weightloss", label: "Berat badan turun" },
  { key: "prev_tb", label: "Riwayat TB sebelumnya" },
];
