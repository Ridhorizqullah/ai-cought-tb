import { useEffect, useRef, useState } from "react";
import {
  AccessibilityInfo,
  Animated,
  Pressable,
  SafeAreaView,
  StyleSheet,
  Text,
  View,
} from "react-native";
import { Audio } from "expo-av";
import { StatusBar } from "expo-status-bar";
import Svg, { Circle, Path, Rect } from "react-native-svg";

import { cekAudio, kirimFusi, kirimTriase } from "./src/api";
import HomeScreen from "./src/screens/HomeScreen";
import RecordScreen from "./src/screens/RecordScreen";
import TriageScreen from "./src/screens/TriageScreen";
import { WARNA } from "./src/theme";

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

function NavIcon({ tab, active }) {
  const color = active ? WARNA.skyDark : WARNA.muted;
  const fill = active ? WARNA.skySoft : "none";

  if (tab === "home") {
    return (
      <Svg width={22} height={22} viewBox="0 0 24 24" fill="none">
        <Path
          d="M3 10.5L12 3l9 7.5V20a1.5 1.5 0 01-1.5 1.5H15v-6h-6v6H4.5A1.5 1.5 0 013 20v-9.5z"
          fill={fill}
          stroke={color}
          strokeWidth={2.2}
          strokeLinejoin="round"
        />
      </Svg>
    );
  }

  if (tab === "record") {
    return (
      <Svg width={22} height={22} viewBox="0 0 24 24" fill="none">
        <Rect
          x={9}
          y={3}
          width={6}
          height={11}
          rx={3}
          fill={fill}
          stroke={color}
          strokeWidth={2.2}
        />
        <Path
          d="M5 11a7 7 0 0014 0M12 18v3M8.5 21h7"
          stroke={color}
          strokeWidth={2.2}
          strokeLinecap="round"
        />
      </Svg>
    );
  }

  return (
    <Svg width={22} height={22} viewBox="0 0 24 24" fill="none">
      <Rect
        x={4}
        y={3}
        width={16}
        height={18}
        rx={3}
        fill={fill}
        stroke={color}
        strokeWidth={2.2}
      />
      <Path
        d="M8 9h8M8 13h5M8 17h4"
        stroke={color}
        strokeWidth={2.2}
        strokeLinecap="round"
      />
      <Circle cx={16.5} cy={16.5} r={1.5} fill={color} />
    </Svg>
  );
}

const NAV_ITEMS = [
  { key: "home", label: "Beranda" },
  { key: "record", label: "Rekam" },
  { key: "triage", label: "Triase" },
];

export default function App() {
  const [layar, setLayar] = useState("home"); // home | record | triage
  const [recording, setRecording] = useState(null);
  const [audioUri, setAudioUri] = useState(null);
  const [detik, setDetik] = useState(0);
  const [gejala, setGejala] = useState(GEJALA_AWAL);
  const [loading, setLoading] = useState(false);
  const [hasil, setHasil] = useState(null);
  const [error, setError] = useState("");
  const [audioStatus, setAudioStatus] = useState({ state: "idle", data: null, error: "" });
  const [rekap, setRekap] = useState({ total: 0, hijau: 0, kuning: 0, merah: 0 });
  const [reduceMotion, setReduceMotion] = useState(false);

  const recordingRef = useRef(null);
  const recBusyRef = useRef(false);
  const audioPromiseRef = useRef(null);
  const fadeAnim = useRef(new Animated.Value(1)).current;
  const slideAnim = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    AccessibilityInfo.isReduceMotionEnabled()
      .then((enabled) => setReduceMotion(Boolean(enabled)))
      .catch(() => {});
  }, []);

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

  useEffect(() => {
    if (reduceMotion) {
      fadeAnim.setValue(1);
      slideAnim.setValue(0);
      return;
    }
    fadeAnim.setValue(0.35);
    slideAnim.setValue(12);
    Animated.parallel([
      Animated.timing(fadeAnim, {
        toValue: 1,
        duration: 220,
        useNativeDriver: true,
      }),
      Animated.spring(slideAnim, {
        toValue: 0,
        speed: 20,
        bounciness: 5,
        useNativeDriver: true,
      }),
    ]).start();
  }, [layar, reduceMotion, fadeAnim, slideAnim]);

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
        setAudioStatus({
          state: "error",
          data: null,
          error: e?.message || "Audio gagal diperiksa.",
        });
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
      await Audio.setAudioModeAsync({
        allowsRecordingIOS: true,
        playsInSilentModeIOS: true,
      });
      const { recording: rec } = await Audio.Recording.createAsync(
        Audio.RecordingOptionsPresets.HIGH_QUALITY
      );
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
      const data = audioData
        ? await kirimFusi(audioData, gejala)
        : await kirimTriase(audioUri, gejala);
      setHasil(data);
      setRekap((r) => ({
        ...r,
        total: r.total + 1,
        ...(Object.prototype.hasOwnProperty.call(r, data?.zona)
          ? { [data.zona]: r[data.zona] + 1 }
          : {}),
      }));
    } catch (e) {
      setError(e.message || "Terjadi kesalahan jaringan.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <SafeAreaView style={s.root}>
      <StatusBar style="dark" />
      <Animated.View
        style={[
          s.content,
          {
            opacity: fadeAnim,
            transform: [{ translateY: slideAnim }],
          },
        ]}
      >
        {layar === "home" && (
          <HomeScreen rekap={rekap} onStart={() => pindahLayar("record")} />
        )}
        {layar === "record" && (
          <RecordScreen
            recording={recording}
            audioUri={audioUri}
            detik={detik}
            error={error}
            rekap={rekap}
            onToggleRekam={toggleRekam}
            onNext={mulaiLanjutGejala}
          />
        )}
        {layar === "triage" && (
          <TriageScreen
            audioUri={audioUri}
            audioStatus={audioStatus}
            gejala={gejala}
            setGejala={setGejala}
            loading={loading}
            hasil={hasil}
            error={error}
            onBack={() => pindahLayar("record")}
            onSubmit={jalankanTriase}
          />
        )}
      </Animated.View>

      <View style={s.bottomBar}>
        {NAV_ITEMS.map(({ key, label }) => {
          const active = layar === key;
          return (
            <Pressable
              key={key}
              onPress={() => pindahLayar(key)}
              accessibilityRole="tab"
              accessibilityState={{ selected: active }}
              accessibilityLabel={`Buka halaman ${label}`}
              style={({ pressed }) => [
                s.navItem,
                active && s.navItemActive,
                pressed && s.navItemPressed,
              ]}
            >
              <NavIcon tab={key} active={active} />
              <Text style={[s.navTxt, active && s.navTxtActive]}>{label}</Text>
            </Pressable>
          );
        })}
      </View>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: WARNA.ice,
  },
  content: {
    flex: 1,
  },
  bottomBar: {
    flexDirection: "row",
    justifyContent: "space-around",
    alignItems: "center",
    backgroundColor: WARNA.white,
    paddingVertical: 8,
    paddingHorizontal: 12,
    borderTopWidth: 2,
    borderTopColor: WARNA.border,
  },
  navItem: {
    flex: 1,
    minHeight: 46,
    alignItems: "center",
    justifyContent: "center",
    paddingVertical: 6,
    marginHorizontal: 4,
    borderRadius: 14,
    gap: 3,
  },
  navItemActive: {
    backgroundColor: WARNA.skySoft,
    borderWidth: 1.5,
    borderColor: WARNA.sky,
  },
  navItemPressed: {
    transform: [{ scale: 0.96 }],
  },
  navTxt: {
    fontSize: 12,
    fontWeight: "700",
    color: WARNA.muted,
  },
  navTxtActive: {
    color: WARNA.skyDark,
    fontWeight: "800",
  },
});
