import { useEffect, useRef } from "react";
import {
  ActivityIndicator,
  Animated,
  Pressable,
  SafeAreaView,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from "react-native";
import Svg, { Circle, Path } from "react-native-svg";

import { SymptomIcon } from "../components/Illustrations";
import ResultCard from "../components/ResultCard";
import TactileButton from "../components/TactileButton";
import { GEJALA_BINER, WARNA, ZONA_STYLE } from "../theme";

const DURASI_BATUK = [
  { value: 1, label: "1 mgg" },
  { value: 2, label: "2 mgg" },
  { value: 3, label: "3 mgg" },
  { value: 4, label: "≥4 mgg" },
];

const ACCENT_BLUE = WARNA.sky || WARNA.cyan || "#1CB0F6";
const ACCENT_DEEP = WARNA.indigo || "#1D4ED8";
const ACCENT_GREEN = WARNA.green || "#58CC02";
const ACCENT_RED = WARNA.red || "#FF4B4B";

function BackArrowIcon({ color }) {
  return (
    <Svg width={20} height={20} viewBox="0 0 24 24" fill="none">
      <Path
        d="M15 18l-6-6 6-6"
        stroke={color}
        strokeWidth={2.8}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </Svg>
  );
}

function CheckBadgeIcon({ active }) {
  if (!active) {
    return (
      <View style={s.uncheckedCircle} />
    );
  }
  return (
    <View style={s.checkedCircle}>
      <Svg width={13} height={13} viewBox="0 0 24 24" fill="none">
        <Path
          d="M5 13l4 4L19 7"
          stroke="#FFFFFF"
          strokeWidth={3.2}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </Svg>
    </View>
  );
}

function StatusCheckIcon({ color }) {
  return (
    <Svg width={18} height={18} viewBox="0 0 24 24" fill="none">
      <Circle cx={12} cy={12} r={10} fill={color} />
      <Path
        d="M7.5 12.5l3 3 6-6.5"
        stroke="#FFFFFF"
        strokeWidth={2.4}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </Svg>
  );
}

function StatusAlertIcon({ color }) {
  return (
    <Svg width={18} height={18} viewBox="0 0 24 24" fill="none">
      <Circle cx={12} cy={12} r={10} fill={color} />
      <Path
        d="M12 7v6M12 16.5h.01"
        stroke="#FFFFFF"
        strokeWidth={2.4}
        strokeLinecap="round"
      />
    </Svg>
  );
}

function SymptomCard({ item, active, onToggle }) {
  const scaleAnim = useRef(new Animated.Value(1)).current;

  function handlePressIn() {
    Animated.spring(scaleAnim, {
      toValue: 0.94,
      tension: 180,
      friction: 10,
      useNativeDriver: true,
    }).start();
  }

  function handlePressOut() {
    Animated.spring(scaleAnim, {
      toValue: 1,
      tension: 140,
      friction: 8,
      useNativeDriver: true,
    }).start();
  }

  return (
    <Animated.View style={[s.symptomCardWrap, { transform: [{ scale: scaleAnim }] }]}>
      <Pressable
        onPress={onToggle}
        onPressIn={handlePressIn}
        onPressOut={handlePressOut}
        accessibilityRole="checkbox"
        accessibilityState={{ checked: active }}
        accessibilityLabel={item.label}
        style={[
          s.symptomCard,
          active ? s.symptomCardActive : s.symptomCardIdle,
        ]}
      >
        <View style={s.symptomCardTop}>
          <View style={[s.iconFrame, active && s.iconFrameActive]}>
            <SymptomIcon name={item.key} active={active} />
          </View>
          <CheckBadgeIcon active={active} />
        </View>
        <Text
          style={[s.symptomLabel, active && s.symptomLabelActive]}
          numberOfLines={2}
        >
          {item.label}
        </Text>
      </Pressable>
    </Animated.View>
  );
}

export default function TriageScreen({
  audioUri,
  audioStatus,
  gejala,
  setGejala,
  loading,
  hasil,
  error,
  onBack,
  onSubmit,
}) {
  const progressAnim = useRef(new Animated.Value(hasil ? 100 : 66)).current;
  const scrollRef = useRef(null);

  const activeCount = GEJALA_BINER.reduce(
    (sum, item) => sum + (gejala?.[item.key] === 1 ? 1 : 0),
    0
  );
  const zStyle = hasil ? ZONA_STYLE[hasil.zona] : null;

  useEffect(() => {
    Animated.timing(progressAnim, {
      toValue: hasil ? 100 : 66,
      duration: 420,
      useNativeDriver: false,
    }).start();

    if (hasil) {
      setTimeout(() => {
        scrollRef.current?.scrollToEnd({ animated: true });
      }, 180);
    }
  }, [hasil, progressAnim]);

  const progressWidth = progressAnim.interpolate({
    inputRange: [0, 100],
    outputRange: ["0%", "100%"],
  });

  function toggleGejala(key) {
    setGejala((prev) => ({
      ...prev,
      [key]: prev[key] === 1 ? 0 : 1,
    }));
  }

  return (
    <SafeAreaView style={s.screen}>
      {/* Sticky Top Header */}
      <View style={s.header}>
        <Pressable
          onPress={onBack}
          accessibilityRole="button"
          accessibilityLabel="Kembali ke rekam batuk"
          style={({ pressed }) => [s.backBtn, pressed && s.backBtnPressed]}
        >
          <BackArrowIcon color={WARNA.ink || "#0F172A"} />
        </Pressable>

        <View style={s.progressCenter}>
          <View style={s.progressTrack}>
            <Animated.View style={[s.progressFill, { width: progressWidth }]} />
          </View>
          <View style={s.stepLabelsRow}>
            <Text style={s.stepDoneText}>1. Rekam {audioUri ? "✓" : ""}</Text>
            <Text style={s.stepCurrentText}>2. Gejala</Text>
            <Text style={[s.stepFutureText, hasil && s.stepCurrentText]}>3. Hasil</Text>
          </View>
        </View>

        <View style={s.counterBadge} accessibilityLabel={`${activeCount} dari 8 gejala dipilih`}>
          <Text style={s.counterText}>{activeCount}/8</Text>
        </View>
      </View>

      <ScrollView
        ref={scrollRef}
        contentContainerStyle={s.scrollContent}
        showsVerticalScrollIndicator={false}
      >
        {/* Audio Background Check Banner */}
        {audioStatus?.state === "loading" && (
          <View style={[s.statusBanner, s.statusLoading]}>
            <ActivityIndicator size="small" color="#0369A1" />
            <Text style={[s.statusText, { color: "#0369A1" }]}>
              Menganalisis suara batuk di latar belakang...
            </Text>
          </View>
        )}

        {audioStatus?.state === "ready" && (
          <View style={[s.statusBanner, s.statusReady]}>
            <StatusCheckIcon color="#15803D" />
            <Text style={[s.statusText, { color: "#15803D" }]}>
              {audioStatus.data?.n_klip ?? 0} segmen batuk terdeteksi — siap digabung dengan gejala
            </Text>
          </View>
        )}

        {audioStatus?.state === "error" && (
          <View style={[s.statusBannerCol, s.statusError]}>
            <View style={s.statusErrorTop}>
              <StatusAlertIcon color="#B91C1C" />
              <Text style={[s.statusText, { color: "#B91C1C" }]}>
                {audioStatus.error || "Audio gagal diperiksa."}
              </Text>
            </View>
            <Pressable
              onPress={onBack}
              accessibilityRole="button"
              accessibilityLabel="Kembali rekam ulang batuk"
              style={s.retryBtn}
            >
              <Text style={s.retryBtnText}>Kembali Rekam Ulang</Text>
            </Pressable>
          </View>
        )}

        {/* Section 1: Cough Duration */}
        <Text style={s.sectionTitle}>Sudah berapa lama batuk?</Text>
        <Text style={s.sectionSub}>Pilih perkiraan durasi batuk dalam minggu</Text>

        <View style={s.durGrid}>
          {DURASI_BATUK.map(({ value, label }) => {
            const active = gejala?.coughdur === value;
            return (
              <Pressable
                key={value}
                onPress={() => setGejala((g) => ({ ...g, coughdur: value }))}
                accessibilityRole="radio"
                accessibilityState={{ selected: active }}
                accessibilityLabel={`Lama batuk ${label}`}
                style={[s.durChip, active ? s.durChipActive : s.durChipIdle]}
              >
                <Text style={[s.durChipText, active && s.durChipTextActive]}>
                  {label}
                </Text>
              </Pressable>
            );
          })}
        </View>

        {/* Section 2: 2-Column Illustrated Symptom Cards */}
        <View style={s.symptomHeaderRow}>
          <View>
            <Text style={s.sectionTitle}>Pilih gejala yang dialami</Text>
            <Text style={s.sectionSub}>Ketuk kartu untuk menandai gejala aktif</Text>
          </View>
        </View>

        <View style={s.symptomGrid}>
          {GEJALA_BINER.map((item) => (
            <SymptomCard
              key={item.key}
              item={item}
              active={gejala?.[item.key] === 1}
              onToggle={() => toggleGejala(item.key)}
            />
          ))}
        </View>

        {/* Submit CTA */}
        <View style={s.ctaWrap}>
          <TactileButton
            title={loading ? "Menganalisis Triase..." : "Analisis Triase"}
            variant="primary"
            loading={loading}
            disabled={loading}
            onPress={onSubmit}
            accessibilityLabel="Analisis Triase"
          />
        </View>

        {!!error && (
          <View style={s.errorBanner} accessibilityRole="alert">
            <StatusAlertIcon color="#B91C1C" />
            <Text style={s.errorText}>{error}</Text>
          </View>
        )}

        {/* Result Card */}
        {hasil && zStyle && <ResultCard hasil={hasil} zStyle={zStyle} />}
      </ScrollView>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({
  screen: {
    flex: 1,
    backgroundColor: WARNA.ice || "#F0F7FF",
  },
  header: {
    flexDirection: "row",
    alignItems: "center",
    paddingHorizontal: 16,
    paddingTop: 12,
    paddingBottom: 12,
    backgroundColor: WARNA.white || "#FFFFFF",
    borderBottomWidth: 2,
    borderBottomColor: WARNA.border || "#DCE8F5",
    gap: 12,
  },
  backBtn: {
    width: 44,
    height: 44,
    borderRadius: 14,
    backgroundColor: WARNA.ice || "#F0F7FF",
    borderWidth: 2,
    borderBottomWidth: 4,
    borderColor: WARNA.border || "#DCE8F5",
    alignItems: "center",
    justifyContent: "center",
  },
  backBtnPressed: {
    transform: [{ translateY: 1 }],
  },
  progressCenter: {
    flex: 1,
    gap: 6,
  },
  progressTrack: {
    height: 12,
    borderRadius: 999,
    backgroundColor: WARNA.ice || "#F0F7FF",
    borderWidth: 1.5,
    borderColor: WARNA.border || "#DCE8F5",
    overflow: "hidden",
  },
  progressFill: {
    height: "100%",
    borderRadius: 999,
    backgroundColor: ACCENT_GREEN,
  },
  stepLabelsRow: {
    flexDirection: "row",
    justifyContent: "space-between",
  },
  stepDoneText: {
    fontSize: 11,
    fontWeight: "700",
    color: ACCENT_GREEN,
  },
  stepCurrentText: {
    fontSize: 11,
    fontWeight: "800",
    color: ACCENT_DEEP,
  },
  stepFutureText: {
    fontSize: 11,
    fontWeight: "700",
    color: WARNA.muted || "#64748B",
  },
  counterBadge: {
    minWidth: 46,
    height: 36,
    paddingHorizontal: 10,
    borderRadius: 12,
    backgroundColor: "#E0F2FE",
    borderWidth: 2,
    borderColor: ACCENT_BLUE,
    alignItems: "center",
    justifyContent: "center",
  },
  counterText: {
    fontSize: 13,
    fontWeight: "800",
    color: ACCENT_DEEP,
    fontVariant: ["tabular-nums"],
  },
  scrollContent: {
    padding: 18,
    paddingBottom: 42,
  },
  statusBanner: {
    flexDirection: "row",
    alignItems: "center",
    gap: 10,
    padding: 12,
    borderRadius: 16,
    borderWidth: 2,
    marginBottom: 16,
  },
  statusBannerCol: {
    padding: 12,
    borderRadius: 16,
    borderWidth: 2,
    marginBottom: 16,
    gap: 10,
  },
  statusErrorTop: {
    flexDirection: "row",
    alignItems: "center",
    gap: 10,
  },
  statusLoading: {
    backgroundColor: "#E0F2FE",
    borderColor: "#7DD3FC",
  },
  statusReady: {
    backgroundColor: "#DCFCE7",
    borderColor: "#86EFAC",
  },
  statusError: {
    backgroundColor: "#FEE2E2",
    borderColor: "#FCA5A5",
  },
  statusText: {
    flex: 1,
    fontSize: 13,
    fontWeight: "700",
    lineHeight: 18,
  },
  retryBtn: {
    alignSelf: "flex-start",
    backgroundColor: WARNA.white || "#FFFFFF",
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 12,
    borderWidth: 2,
    borderBottomWidth: 3,
    borderColor: "#FCA5A5",
    minHeight: 40,
    justifyContent: "center",
  },
  retryBtnText: {
    fontSize: 12.5,
    fontWeight: "800",
    color: "#B91C1C",
  },
  sectionTitle: {
    fontSize: 18,
    fontWeight: "800",
    color: WARNA.ink || "#0F172A",
  },
  sectionSub: {
    fontSize: 13,
    color: WARNA.muted || "#64748B",
    marginTop: 2,
    marginBottom: 12,
  },
  durGrid: {
    flexDirection: "row",
    gap: 8,
    marginBottom: 22,
  },
  durChip: {
    flex: 1,
    minHeight: 46,
    borderRadius: 16,
    borderWidth: 2,
    borderBottomWidth: 4,
    alignItems: "center",
    justifyContent: "center",
    paddingHorizontal: 6,
  },
  durChipIdle: {
    backgroundColor: WARNA.white || "#FFFFFF",
    borderColor: WARNA.border || "#DCE8F5",
  },
  durChipActive: {
    backgroundColor: ACCENT_BLUE,
    borderColor: "#0284C7",
  },
  durChipText: {
    fontSize: 13.5,
    fontWeight: "800",
    color: WARNA.ink || "#0F172A",
  },
  durChipTextActive: {
    color: "#FFFFFF",
  },
  symptomHeaderRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "flex-end",
  },
  symptomGrid: {
    flexDirection: "row",
    flexWrap: "wrap",
    justifyContent: "space-between",
    rowGap: 12,
  },
  symptomCardWrap: {
    width: "48.2%",
  },
  symptomCard: {
    borderRadius: 20,
    borderWidth: 2,
    borderBottomWidth: 5,
    padding: 13,
    minHeight: 118,
    justifyContent: "space-between",
  },
  symptomCardIdle: {
    backgroundColor: WARNA.white || "#FFFFFF",
    borderColor: WARNA.border || "#DCE8F5",
  },
  symptomCardActive: {
    backgroundColor: "#E0F2FE",
    borderColor: ACCENT_BLUE,
  },
  symptomCardTop: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "flex-start",
  },
  iconFrame: {
    width: 44,
    height: 44,
    borderRadius: 14,
    backgroundColor: WARNA.ice || "#F0F7FF",
    alignItems: "center",
    justifyContent: "center",
  },
  iconFrameActive: {
    backgroundColor: WARNA.white || "#FFFFFF",
  },
  uncheckedCircle: {
    width: 22,
    height: 22,
    borderRadius: 11,
    borderWidth: 2,
    borderColor: WARNA.border || "#DCE8F5",
    backgroundColor: WARNA.ice || "#F0F7FF",
  },
  checkedCircle: {
    width: 22,
    height: 22,
    borderRadius: 11,
    backgroundColor: ACCENT_BLUE,
    alignItems: "center",
    justifyContent: "center",
  },
  symptomLabel: {
    marginTop: 10,
    fontSize: 13.5,
    fontWeight: "700",
    color: WARNA.ink || "#0F172A",
    lineHeight: 18,
  },
  symptomLabelActive: {
    color: "#0369A1",
    fontWeight: "800",
  },
  ctaWrap: {
    marginTop: 22,
  },
  errorBanner: {
    marginTop: 12,
    flexDirection: "row",
    alignItems: "center",
    gap: 10,
    padding: 12,
    borderRadius: 14,
    backgroundColor: "#FEE2E2",
    borderWidth: 2,
    borderColor: ACCENT_RED,
  },
  errorText: {
    flex: 1,
    fontSize: 13,
    fontWeight: "700",
    color: "#B91C1C",
  },
});
