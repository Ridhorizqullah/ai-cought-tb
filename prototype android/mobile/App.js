import { useEffect, useRef, useState } from "react";
import { ActivityIndicator, Pressable, SafeAreaView, ScrollView, StyleSheet, Switch, Text, View } from "react-native";
import { Audio } from "expo-av";
import { StatusBar } from "expo-status-bar";
import Svg, { Circle, Path } from "react-native-svg";

import { cekAudio, kirimFusi, kirimTriase } from "./src/api";
import { GEJALA_BINER, WARNA, ZONA_STYLE } from "./src/theme";

const GEJALA_AWAL = {
  coughdur: 1,
  cough_productive: 0,
  haemoptysis: 0,
  chestpain: 0,
  shortbreath: 0,
  fever: 0,
  ngtsweats: 0,
  weightloss: 0,
  prev_tb: 0,
};

function IlustrasiGelombang() {
  return (
    <Svg width={240} height={220} viewBox="0 0 240 220" style={{ alignSelf: "center", marginVertical: 12 }}>
      <Circle cx={70} cy={65} r={42} fill="#0F172A" />
      <Circle cx={165} cy={70} r={44} fill={WARNA.cyan} />
      <Circle cx={120} cy={155} r={46} fill={WARNA.indigo} />
      <Circle cx={55} cy={145} r={24} fill="#CBD5E1" />
      <Path d="M25 110 Q85 60 125 110 T215 110" stroke={WARNA.white} strokeWidth={6} fill="none" />
      <Path d="M25 126 Q85 76 125 126 T215 126" stroke={WARNA.ink} strokeWidth={2} fill="none" />
    </Svg>
  );
}

export default function App() {
  const [layar, setLayar] = useState("home"); // home | record | triage
  const [recording, setRecording] = useState(null);
  const [audioUri, setAudioUri] = useState(null);
  const [detik, setDetik] = useState(0);
  const [gejala, setGejala] = useState(GEJALA_AWAL);
  const [loading, setLoading] = useState(false);
  const [hasil, setHasil] = useState(null);
  const [error, setError] = useState("");
  const [audioStatus, setAudioStatus] = useState({ state: "idle", data: null, error: "" }); // idle | loading | ready | error
  const [rekap, setRekap] = useState({ total: 0, hijau: 0, kuning: 0, merah: 0 });
  const recordingRef = useRef(null);
  const recBusyRef = useRef(false);
  const audioPromiseRef = useRef(null);

  useEffect(() => {
    recordingRef.current = recording;
  }, [recording]);

  useEffect(() => {
    if (!recording) return;
    const id = setInterval(() => setDetik((d) => d + 1), 1000);
    return () => clearInterval(id);
  }, [recording]);

  useEffect(() => {
    return () => {
      recordingRef.current?.stopAndUnloadAsync().catch(() => {});
    };
  }, []);

  async function pindahLayar(tujuan) {
    if (recordingRef.current) {
      const aktif = recordingRef.current;
      recordingRef.current = null;
      setRecording(null);
      await aktif.stopAndUnloadAsync().catch(() => {});
      setAudioUri(aktif.getURI());
    }
    setLayar(tujuan);
  }

  function mulaiLanjutGejala() {
    if (!audioUri || recording) return;
    setError("");
    setHasil(null);
    setAudioStatus({ state: "loading", data: null, error: "" });
    const p = cekAudio(audioUri)
      .then((data) => {
        setAudioStatus({ state: "ready", data, error: "" });
        return data;
      })
      .catch((e) => {
        setAudioStatus({ state: "error", data: null, error: e?.message || "Audio gagal diperiksa." });
        return null;
      });
    audioPromiseRef.current = p;
    setLayar("triage");
  }

  async function toggleRekam() {
    if (recBusyRef.current) return;
    recBusyRef.current = true;
    setError("");
    try {
      if (recordingRef.current) {
        const aktif = recordingRef.current;
        recordingRef.current = null;
        await aktif.stopAndUnloadAsync();
        setAudioUri(aktif.getURI());
        setRecording(null);
        return;
      }
      const perm = await Audio.requestPermissionsAsync();
      if (!perm.granted) {
        setError("Izin mikrofon diperlukan untuk merekam batuk.");
        return;
      }
      await Audio.setAudioModeAsync({ allowsRecordingIOS: true, playsInSilentModeIOS: true });
      const { recording: rec } = await Audio.Recording.createAsync(Audio.RecordingOptionsPresets.HIGH_QUALITY);
      recordingRef.current = rec;
      setAudioUri(null);
      setHasil(null);
      setAudioStatus({ state: "idle", data: null, error: "" });
      setDetik(0);
      setRecording(rec);
    } catch (e) {
      setRecording(null);
      setError(e?.message || "Gagal merekam audio.");
    } finally {
      recBusyRef.current = false;
    }
  }

  async function jalankanTriase() {
    setLoading(true);
    setError("");
    try {
      let audioData = audioStatus.data;
      if (!audioData && audioStatus.state === "loading" && audioPromiseRef.current) {
        audioData = await audioPromiseRef.current;
      }
      const data = audioData ? await kirimFusi(audioData, gejala) : await kirimTriase(audioUri, gejala);
      setHasil(data);
      setRekap((r) => ({
        ...r,
        total: r.total + 1,
        ...(Object.prototype.hasOwnProperty.call(r, data?.zona) ? { [data.zona]: r[data.zona] + 1 } : {}),
      }));
    } catch (e) {
      setError(e.message || "Terjadi kesalahan jaringan.");
    } finally {
      setLoading(false);
    }
  }

  if (layar === "home") {
    return (
      <SafeAreaView style={[s.screen, { backgroundColor: WARNA.ice }]}>
        <StatusBar style="dark" />
        <View style={s.pad}>
          <IlustrasiGelombang />
          <Text style={s.heroTitle}>Skrining Awal{"\n"}Batuk TB</Text>
          <Text style={s.heroSub}>
            Rekam suara batuk dan isi 9 gejala klinis untuk triase risiko awal berbasis AI. Bukan pengganti diagnosis medis.
          </Text>
          <Pressable style={s.pillBtn} onPress={() => pindahLayar("record")}>
            <Text style={s.pillText}>Mulai Skrining</Text>
          </Pressable>
        </View>
      </SafeAreaView>
    );
  }

  if (layar === "record") {
    return (
      <SafeAreaView style={[s.screen, { backgroundColor: WARNA.indigo }]}>
        <StatusBar style="light" />
        <ScrollView contentContainerStyle={s.pad}>
          <Text style={s.dashTitle}>TriaBatuk</Text>
          <Text style={s.dashSub}>Rekam 3–10 detik batuk di tempat tenang</Text>

          <View style={s.indigoMainCard}>
            <Text style={s.cardLabel}>{recording ? `Merekam... ${detik} dtk` : audioUri ? `Rekaman siap (${detik} dtk)` : "Belum ada rekaman"}</Text>
            <Pressable style={[s.recBtn, recording && { backgroundColor: "#DC2626" }]} onPress={toggleRekam}>
              <Text style={s.recBtnText}>{recording ? "Hentikan Rekaman" : audioUri ? "Rekam Ulang" : "Mulai Rekam Batuk"}</Text>
            </Pressable>
            {audioUri && !recording && (
              <Pressable style={s.nextBtn} onPress={mulaiLanjutGejala}>
                <Text style={s.nextBtnText}>Lanjut Isi Gejala →</Text>
              </Pressable>
            )}
            {!!error && <Text style={s.errLight}>{error}</Text>}
          </View>

          <Text style={s.sectionLight}>Ringkasan Sesi</Text>
          <View style={s.bentoGrid}>
            {[
              ["Total", rekap.total],
              ["Hijau", rekap.hijau],
              ["Kuning", rekap.kuning],
              ["Merah", rekap.merah],
            ].map(([lbl, val]) => (
              <View key={lbl} style={s.bentoCard}>
                <Text style={s.bentoNum}>{val}</Text>
                <Text style={s.bentoLbl}>{lbl}</Text>
              </View>
            ))}
          </View>
        </ScrollView>
        <View style={s.bottomBar}>
          <Pressable onPress={() => pindahLayar("home")}><Text style={s.navTxt}>Beranda</Text></Pressable>
          <Pressable onPress={() => pindahLayar("record")}><Text style={[s.navTxt, { color: WARNA.cyan }]}>Rekam</Text></Pressable>
          <Pressable onPress={() => pindahLayar("triage")}><Text style={s.navTxt}>Triase</Text></Pressable>
        </View>
      </SafeAreaView>
    );
  }

  const zStyle = hasil ? ZONA_STYLE[hasil.zona] : null;
  return (
    <SafeAreaView style={[s.screen, { backgroundColor: WARNA.ice }]}>
      <StatusBar style="dark" />
      <ScrollView contentContainerStyle={s.pad}>
        <Pressable onPress={() => pindahLayar("record")}><Text style={s.back}>← Kembali ke Rekam</Text></Pressable>
        <View style={s.stepRow}>
          <Text style={s.stepPill}>1. Rekam {audioUri ? "✓" : ""}</Text>
          <Text style={[s.stepPill, s.stepActive]}>2. Gejala</Text>
          <Text style={[s.stepPill, hasil && s.stepActive]}>3. Hasil</Text>
        </View>

        {audioStatus.state === "loading" && (
          <View style={[s.statusBox, { backgroundColor: "#E0F2FE" }]}>
            <Text style={[s.statusTxt, { color: "#0369A1" }]}>Menganalisis suara batuk di latar belakang...</Text>
          </View>
        )}
        {audioStatus.state === "ready" && (
          <View style={[s.statusBox, { backgroundColor: "#DCFCE7" }]}>
            <Text style={[s.statusTxt, { color: "#15803D" }]}>
              ✓ {audioStatus.data.n_klip} segmen batuk terdeteksi — siap digabung dengan gejala
            </Text>
          </View>
        )}
        {audioStatus.state === "error" && (
          <View style={[s.statusBox, { backgroundColor: "#FEE2E2" }]}>
            <Text style={[s.statusTxt, { color: "#B91C1C" }]}>{audioStatus.error}</Text>
            <Pressable onPress={() => pindahLayar("record")} style={{ marginTop: 6 }}>
              <Text style={{ color: "#B91C1C", fontWeight: "800", textDecorationLine: "underline" }}>Kembali Rekam Ulang →</Text>
            </Pressable>
          </View>
        )}

        <Text style={s.sectionDark}>Lama Batuk (minggu)</Text>
        <View style={s.durRow}>
          {[1, 2, 3, 4].map((w) => (
            <Pressable
              key={w}
              style={[s.durChip, gejala.coughdur === w && { backgroundColor: WARNA.indigo }]}
              onPress={() => setGejala((g) => ({ ...g, coughdur: w }))}
            >
              <Text style={[s.durTxt, gejala.coughdur === w && { color: WARNA.white }]}>{w === 4 ? "≥4 mgg" : `${w} mgg`}</Text>
            </Pressable>
          ))}
        </View>

        {GEJALA_BINER.map(({ key, label }) => (
          <View key={key} style={s.symptomCard}>
            <Text style={s.symptomTxt}>{label}</Text>
            <Switch
              value={gejala[key] === 1}
              onValueChange={(v) => setGejala((g) => ({ ...g, [key]: v ? 1 : 0 }))}
              trackColor={{ true: WARNA.cyan, false: "#94A3B8" }}
            />
          </View>
        ))}

        <Pressable style={[s.pillBtn, { backgroundColor: WARNA.indigo, width: "100%", alignItems: "center", marginTop: 12 }]} onPress={jalankanTriase} disabled={loading}>
          {loading ? <ActivityIndicator color={WARNA.white} /> : <Text style={[s.pillText, { color: WARNA.white }]}>Analisis Triase</Text>}
        </Pressable>
        {!!error && <Text style={s.errDark}>{error}</Text>}

        {hasil && zStyle && (
          <View style={[s.resultCard, { borderColor: zStyle.fg, backgroundColor: zStyle.bg }]}>
            <Text style={[s.zoneBadge, { color: zStyle.fg }]}>{zStyle.label}</Text>
            <Text style={s.scoreMono}>
              Skor: {hasil.skor_persen ?? "-"}%  |  Ketidakpastian: ±{hasil.ketidakpastian_persen ?? "-"}%
            </Text>
            <Text style={s.scoreMono}>Segmen batuk: {hasil.segmen_batuk?.n_segmen ?? 0} ({hasil.segmen_batuk?.total_detik ?? 0} dtk)</Text>

            {!!hasil.alasan_zona && (
              <>
                <Text style={s.subHeading}>Mengapa Hasil Ini Muncul</Text>
                <Text style={s.advice}>{hasil.alasan_zona}</Text>
              </>
            )}
            {!!hasil.analisis_faktor && (
              <>
                <Text style={s.subHeading}>Rincian Audio & Gejala</Text>
                <Text style={s.advice}>{hasil.analisis_faktor}</Text>
              </>
            )}
            {Array.isArray(hasil.penanggulangan) && hasil.penanggulangan.length > 0 && (
              <>
                <Text style={s.subHeading}>Langkah Penanggulangan</Text>
                {hasil.penanggulangan.map((p, idx) => (
                  <Text key={idx} style={s.bullet}>{idx + 1}. {p}</Text>
                ))}
              </>
            )}
            <Text style={s.disclaimer}>{hasil.penafian}</Text>
          </View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({
  screen: { flex: 1 },
  pad: { padding: 20, paddingBottom: 40 },
  heroTitle: { fontSize: 32, fontWeight: "800", color: WARNA.ink, marginTop: 12 },
  heroSub: { fontSize: 15, color: WARNA.muted, marginTop: 10, lineHeight: 22 },
  pillBtn: { backgroundColor: WARNA.white, paddingVertical: 14, paddingHorizontal: 26, borderRadius: 28, alignSelf: "flex-start", marginTop: 24, elevation: 2 },
  pillText: { fontSize: 16, fontWeight: "700", color: WARNA.ink },
  dashTitle: { fontSize: 28, fontWeight: "800", color: WARNA.white, marginTop: 8 },
  dashSub: { fontSize: 14, color: "#CBD5E1", marginBottom: 18 },
  indigoMainCard: { backgroundColor: WARNA.indigoCard, borderRadius: 20, padding: 18, marginBottom: 22 },
  cardLabel: { color: WARNA.white, fontSize: 16, fontWeight: "700", marginBottom: 12 },
  recBtn: { backgroundColor: WARNA.cyan, borderRadius: 14, paddingVertical: 14, alignItems: "center" },
  recBtnText: { color: WARNA.ink, fontWeight: "800", fontSize: 15 },
  nextBtn: { marginTop: 12, paddingVertical: 10, alignItems: "center", borderRadius: 12, backgroundColor: "rgba(255,255,255,0.16)" },
  nextBtnText: { color: WARNA.white, fontWeight: "700" },
  sectionLight: { color: WARNA.white, fontSize: 18, fontWeight: "700", marginBottom: 12 },
  bentoGrid: { flexDirection: "row", flexWrap: "wrap", justifyContent: "space-between" },
  bentoCard: { width: "48%", backgroundColor: WARNA.indigoCard, borderRadius: 18, padding: 18, marginBottom: 12, alignItems: "center" },
  bentoNum: { fontSize: 28, fontWeight: "800", color: WARNA.white, fontVariant: ["tabular-nums"] },
  bentoLbl: { fontSize: 13, color: "#CBD5E1", marginTop: 4 },
  bottomBar: { flexDirection: "row", justifyContent: "space-around", paddingVertical: 14, borderTopWidth: 1, borderTopColor: "rgba(255,255,255,0.15)" },
  navTxt: { color: WARNA.white, fontWeight: "700" },
  back: { color: WARNA.indigo, fontWeight: "700", marginBottom: 12 },
  stepRow: { flexDirection: "row", gap: 8, marginBottom: 12 },
  stepPill: { paddingVertical: 6, paddingHorizontal: 12, borderRadius: 16, backgroundColor: WARNA.white, color: WARNA.muted, fontWeight: "700", fontSize: 12 },
  stepActive: { backgroundColor: WARNA.indigo, color: WARNA.white },
  statusBox: { borderRadius: 12, padding: 10, marginBottom: 14 },
  statusTxt: { fontSize: 13, fontWeight: "700" },
  sectionDark: { fontSize: 15, fontWeight: "700", color: WARNA.ink, marginBottom: 8 },
  durRow: { flexDirection: "row", gap: 8, marginBottom: 14 },
  durChip: { flex: 1, paddingVertical: 10, borderRadius: 12, backgroundColor: WARNA.white, alignItems: "center" },
  durTxt: { fontWeight: "700", color: WARNA.ink, fontSize: 13 },
  symptomCard: { flexDirection: "row", justifyContent: "space-between", alignItems: "center", backgroundColor: WARNA.indigo, borderRadius: 16, paddingHorizontal: 16, paddingVertical: 10, marginBottom: 8 },
  symptomTxt: { color: WARNA.white, fontWeight: "600", fontSize: 14 },
  resultCard: { marginTop: 18, padding: 16, borderRadius: 18, borderWidth: 2 },
  zoneBadge: { fontSize: 16, fontWeight: "800", marginBottom: 6 },
  scoreMono: { fontSize: 13, fontWeight: "700", color: WARNA.ink, fontVariant: ["tabular-nums"], marginBottom: 4 },
  subHeading: { fontSize: 13, fontWeight: "800", color: WARNA.ink, marginTop: 10, marginBottom: 2 },
  advice: { fontSize: 13, color: WARNA.ink, lineHeight: 19 },
  bullet: { fontSize: 13, color: WARNA.ink, lineHeight: 19, marginTop: 2 },
  disclaimer: { fontSize: 12, color: WARNA.muted, marginTop: 12, fontStyle: "italic" },
  errLight: { color: "#FECACA", marginTop: 10, fontWeight: "600" },
  errDark: { color: "#B91C1C", marginTop: 10, fontWeight: "700" },
});
