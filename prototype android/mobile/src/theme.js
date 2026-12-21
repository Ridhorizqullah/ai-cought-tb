export const WARNA = {
  // Playful health palette (Duolingo-inspired)
  sky: "#1CB0F6",
  skyDark: "#1899D6",
  skySoft: "#E0F4FF",
  ocean: "#0EA5E9",
  cobalt: "#1D4ED8",
  cobaltDark: "#1E40AF",

  green: "#58CC02",
  greenDark: "#46A302",
  greenSoft: "#E9FBD9",

  amber: "#FF9600",
  amberDark: "#CC7800",
  amberSoft: "#FFF3DC",

  red: "#FF4B4B",
  redDark: "#D92D2D",
  redSoft: "#FFE5E5",

  // Neutrals
  ice: "#F0F7FF",
  white: "#FFFFFF",
  ink: "#0F172A",
  muted: "#64748B",
  border: "#DCE8F5",
  disabled: "#E2E8F0",
  disabledDark: "#CBD5E1",

  // Backward-compatible aliases
  indigo: "#1D4ED8",
  indigoCard: "#1CB0F6",
  cyan: "#0EA5E9",
};

export const RADIUS = {
  sm: 10,
  md: 14,
  lg: 18,
  xl: 24,
  pill: 999,
};

export const SPACING = {
  xs: 4,
  sm: 8,
  md: 14,
  lg: 20,
  xl: 28,
};

export const SHADOW = {
  tactileCard: {
    borderWidth: 2,
    borderBottomWidth: 4,
    borderColor: WARNA.border,
  },
  tactileActive: {
    borderWidth: 2,
    borderBottomWidth: 4,
    borderColor: WARNA.skyDark,
  },
  soft: {
    shadowColor: "#0F172A",
    shadowOffset: { width: 0, height: 3 },
    shadowOpacity: 0.08,
    shadowRadius: 8,
    elevation: 3,
  },
};

export const ZONA_STYLE = {
  hijau: {
    bg: "#DCFCE7",
    fg: "#15803D",
    border: "#58CC02",
    label: "ZONA HIJAU — Risiko Rendah",
  },
  kuning: {
    bg: "#FEF3C7",
    fg: "#B45309",
    border: "#FF9600",
    label: "ZONA KUNING — Perlu Rekam Ulang / Konsultasi",
  },
  merah: {
    bg: "#FEE2E2",
    fg: "#B91C1C",
    border: "#FF4B4B",
    label: "ZONA MERAH — Prioritas Rujuk BTA/GeneXpert",
  },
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
