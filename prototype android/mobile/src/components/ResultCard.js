import { useEffect, useRef } from "react";
import { Animated, StyleSheet, Text, View } from "react-native";
import Svg, { Circle, Path } from "react-native-svg";

import { WARNA } from "../theme";
import { ZoneTrophyIllustration } from "./Illustrations";

function clampPercent(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return 0;
  return Math.max(0, Math.min(100, num));
}

function WaveChipIcon({ color }) {
  return (
    <Svg width={16} height={16} viewBox="0 0 24 24" fill="none">
      <Path
        d="M3 12h2.5l2-6 3 12 3-9 2 5 1.5-2H21"
        stroke={color}
        strokeWidth={2.4}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </Svg>
  );
}

function InfoDotIcon({ color }) {
  return (
    <Svg width={16} height={16} viewBox="0 0 24 24" fill="none">
      <Circle cx={12} cy={12} r={9} stroke={color} strokeWidth={2.2} />
      <Path d="M12 11v5M12 8h.01" stroke={color} strokeWidth={2.4} strokeLinecap="round" />
    </Svg>
  );
}

export default function ResultCard({ hasil, zStyle }) {
  const entrance = useRef(new Animated.Value(0)).current;
  const barAnim = useRef(new Animated.Value(0)).current;

  const targetPercent = clampPercent(hasil?.skor_persen);
  const zona = hasil?.zona || "kuning";
  const accentColor = zStyle?.fg || WARNA.indigo || "#1CB0F6";
  const softBg = zStyle?.bg || "#FEF3C7";
  const nSegmen = hasil?.segmen_batuk?.n_segmen ?? 0;
  const totalDetik = hasil?.segmen_batuk?.total_detik ?? 0;

  useEffect(() => {
    if (!hasil) return;
    entrance.setValue(0);
    barAnim.setValue(0);

    Animated.parallel([
      Animated.spring(entrance, {
        toValue: 1,
        tension: 65,
        friction: 8,
        useNativeDriver: true,
      }),
      Animated.timing(barAnim, {
        toValue: targetPercent,
        duration: 650,
        useNativeDriver: false,
      }),
    ]).start();
  }, [hasil, targetPercent, entrance, barAnim]);

  if (!hasil || !zStyle) return null;

  const cardTranslateY = entrance.interpolate({
    inputRange: [0, 1],
    outputRange: [20, 0],
  });
  const cardScale = entrance.interpolate({
    inputRange: [0, 1],
    outputRange: [0.95, 1],
  });
  const barWidth = barAnim.interpolate({
    inputRange: [0, 100],
    outputRange: ["0%", "100%"],
  });

  return (
    <Animated.View
      accessibilityRole="summary"
      accessibilityLabel={`Hasil triase ${zStyle.label}, skor ${hasil.skor_persen ?? 0} persen`}
      style={[
        s.card,
        {
          borderColor: accentColor,
          opacity: entrance,
          transform: [{ translateY: cardTranslateY }, { scale: cardScale }],
        },
      ]}
    >
      {/* Top Zone Hero Banner */}
      <View style={[s.heroBanner, { backgroundColor: softBg, borderColor: accentColor }]}>
        <View style={s.trophyWrap}>
          <ZoneTrophyIllustration zona={zona} size={64} />
        </View>
        <View style={s.heroTextWrap}>
          <View style={[s.zonePill, { backgroundColor: accentColor }]}>
            <Text style={s.zonePillText}>HASIL TRIASE AI</Text>
          </View>
          <Text style={[s.zoneTitle, { color: accentColor }]}>{zStyle.label}</Text>
        </View>
      </View>

      {/* Risk Score Progress Bar + Uncertainty */}
      <View style={s.scoreSection}>
        <View style={s.scoreHeader}>
          <Text style={s.scoreLabel}>Skor Risiko TB</Text>
          <View style={s.scoreValueRow}>
            <Text style={[s.scorePercent, { color: accentColor }]}>
              {hasil.skor_persen ?? "-"}%
            </Text>
            <View style={s.uncertaintyPill}>
              <Text style={s.uncertaintyText}>
                ±{hasil.ketidakpastian_persen ?? "-"}%
              </Text>
            </View>
          </View>
        </View>

        <View style={s.progressTrack}>
          <Animated.View
            style={[
              s.progressFill,
              { backgroundColor: accentColor, width: barWidth },
            ]}
          />
        </View>

        {/* Cough Segment Chip */}
        <View style={s.chipRow}>
          <View style={[s.segmentChip, { borderColor: WARNA.border || "#DCE8F5" }]}>
            <WaveChipIcon color={WARNA.indigo || "#1CB0F6"} />
            <Text style={s.segmentChipText}>
              {nSegmen} segmen batuk • {totalDetik} dtk
            </Text>
          </View>
        </View>
      </View>

      {/* Section: Alasan Zona */}
      {!!hasil.alasan_zona && (
        <View style={s.sectionBlock}>
          <Text style={s.sectionHeading}>Mengapa Hasil Ini Muncul</Text>
          <Text style={s.sectionBody}>{hasil.alasan_zona}</Text>
        </View>
      )}

      {/* Section: Analisis Faktor */}
      {!!hasil.analisis_faktor && (
        <View style={s.sectionBlock}>
          <Text style={s.sectionHeading}>Rincian Audio & Gejala</Text>
          <Text style={s.sectionBody}>{hasil.analisis_faktor}</Text>
        </View>
      )}

      {/* Section: Penanggulangan */}
      {Array.isArray(hasil.penanggulangan) && hasil.penanggulangan.length > 0 && (
        <View style={s.sectionBlock}>
          <Text style={s.sectionHeading}>Langkah Penanggulangan</Text>
          <View style={s.stepsList}>
            {hasil.penanggulangan.map((step, idx) => (
              <View key={idx} style={s.stepItem}>
                <View style={[s.stepNumberBadge, { backgroundColor: softBg, borderColor: accentColor }]}>
                  <Text style={[s.stepNumberText, { color: accentColor }]}>{idx + 1}</Text>
                </View>
                <Text style={s.stepText}>{step}</Text>
              </View>
            ))}
          </View>
        </View>
      )}

      {/* Disclaimer */}
      {!!hasil.penafian && (
        <View style={s.disclaimerBox}>
          <InfoDotIcon color={WARNA.muted || "#64748B"} />
          <Text style={s.disclaimerText}>{hasil.penafian}</Text>
        </View>
      )}
    </Animated.View>
  );
}

const s = StyleSheet.create({
  card: {
    marginTop: 20,
    backgroundColor: WARNA.white || "#FFFFFF",
    borderRadius: 24,
    borderWidth: 2,
    borderBottomWidth: 5,
    padding: 16,
  },
  heroBanner: {
    flexDirection: "row",
    alignItems: "center",
    borderRadius: 18,
    borderWidth: 1.5,
    padding: 12,
    gap: 12,
  },
  trophyWrap: {
    width: 64,
    height: 64,
    alignItems: "center",
    justifyContent: "center",
  },
  heroTextWrap: {
    flex: 1,
  },
  zonePill: {
    alignSelf: "flex-start",
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 8,
    marginBottom: 5,
  },
  zonePillText: {
    color: "#FFFFFF",
    fontSize: 10,
    fontWeight: "800",
    letterSpacing: 0.6,
  },
  zoneTitle: {
    fontSize: 15,
    fontWeight: "800",
    lineHeight: 20,
  },
  scoreSection: {
    marginTop: 16,
    paddingBottom: 14,
    borderBottomWidth: 1.5,
    borderBottomColor: WARNA.border || "#DCE8F5",
  },
  scoreHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 8,
  },
  scoreLabel: {
    fontSize: 14,
    fontWeight: "700",
    color: WARNA.ink || "#0F172A",
  },
  scoreValueRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
  },
  scorePercent: {
    fontSize: 22,
    fontWeight: "900",
    fontVariant: ["tabular-nums"],
  },
  uncertaintyPill: {
    backgroundColor: WARNA.ice || "#F0F7FF",
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 10,
    borderWidth: 1,
    borderColor: WARNA.border || "#DCE8F5",
  },
  uncertaintyText: {
    fontSize: 12,
    fontWeight: "700",
    color: WARNA.muted || "#64748B",
    fontVariant: ["tabular-nums"],
  },
  progressTrack: {
    height: 14,
    borderRadius: 999,
    backgroundColor: WARNA.ice || "#F0F7FF",
    borderWidth: 1.5,
    borderColor: WARNA.border || "#DCE8F5",
    overflow: "hidden",
  },
  progressFill: {
    height: "100%",
    borderRadius: 999,
  },
  chipRow: {
    flexDirection: "row",
    marginTop: 10,
  },
  segmentChip: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    backgroundColor: WARNA.ice || "#F0F7FF",
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 12,
    borderWidth: 1.5,
  },
  segmentChipText: {
    fontSize: 12,
    fontWeight: "700",
    color: WARNA.ink || "#0F172A",
    fontVariant: ["tabular-nums"],
  },
  sectionBlock: {
    marginTop: 14,
  },
  sectionHeading: {
    fontSize: 14,
    fontWeight: "800",
    color: WARNA.ink || "#0F172A",
    marginBottom: 6,
  },
  sectionBody: {
    fontSize: 13.5,
    lineHeight: 20,
    color: "#334155",
  },
  stepsList: {
    gap: 8,
    marginTop: 2,
  },
  stepItem: {
    flexDirection: "row",
    alignItems: "flex-start",
    gap: 10,
  },
  stepNumberBadge: {
    width: 24,
    height: 24,
    borderRadius: 8,
    borderWidth: 1.5,
    alignItems: "center",
    justifyContent: "center",
    marginTop: 1,
  },
  stepNumberText: {
    fontSize: 12,
    fontWeight: "800",
    fontVariant: ["tabular-nums"],
  },
  stepText: {
    flex: 1,
    fontSize: 13.5,
    lineHeight: 20,
    color: "#334155",
  },
  disclaimerBox: {
    marginTop: 16,
    flexDirection: "row",
    alignItems: "flex-start",
    gap: 8,
    backgroundColor: WARNA.ice || "#F0F7FF",
    padding: 12,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: WARNA.border || "#DCE8F5",
  },
  disclaimerText: {
    flex: 1,
    fontSize: 12,
    lineHeight: 17,
    color: WARNA.muted || "#64748B",
  },
});
