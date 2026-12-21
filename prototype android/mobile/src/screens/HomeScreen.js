import React, { useEffect, useRef, useState } from "react";
import {
  AccessibilityInfo,
  Animated,
  Dimensions,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from "react-native";
import Svg, { Circle, Path, Rect } from "react-native-svg";

import { HeroMascotIllustration } from "../components/Illustrations";
import TactileButton from "../components/TactileButton";
import { WARNA } from "../theme";

const { width: SCREEN_WIDTH } = Dimensions.get("window");
const HORIZONTAL_PAD = 20;
const CARD_WIDTH = Math.min(SCREEN_WIDTH - HORIZONTAL_PAD * 2, 420);
const CARD_GAP = 12;
const SNAP_INTERVAL = CARD_WIDTH + CARD_GAP;

const PALETTE = {
  bg: WARNA.ice ?? "#F0F7FF",
  white: WARNA.white ?? "#FFFFFF",
  sky: WARNA.sky ?? WARNA.cyan ?? "#1CB0F6",
  skyDark: WARNA.skyDark ?? WARNA.cobalt ?? WARNA.indigo ?? "#0284C7",
  green: WARNA.green ?? "#58CC02",
  amber: WARNA.amber ?? "#FF9600",
  coral: WARNA.coral ?? "#FF4B4B",
  ink: WARNA.ink ?? "#0F172A",
  muted: WARNA.muted ?? "#64748B",
  border: WARNA.border ?? "#DCE8F5",
};

const FITUR_LANGKAH = [
  {
    id: "rekam",
    step: "1. Rekam Batuk",
    subtitle: "Rekam suara batuk 3–10 detik di tempat tenang.",
    badge: "Langkah 1",
    accent: PALETTE.sky,
    tint: "#E0F2FE",
  },
  {
    id: "gejala",
    step: "2. Cek 9 Gejala",
    subtitle: "Pilih lama batuk dan 8 gejala klinis dengan cepat.",
    badge: "Langkah 2",
    accent: PALETTE.amber,
    tint: "#FEF3C7",
  },
  {
    id: "hasil",
    step: "3. Hasil Triase AI",
    subtitle: "Lihat zona risiko & saran langkah lanjut secara instan.",
    badge: "Langkah 3",
    accent: PALETTE.green,
    tint: "#DCFCE7",
  },
];

function StepIcon({ id, color }) {
  if (id === "rekam") {
    return (
      <Svg width={28} height={28} viewBox="0 0 28 28" fill="none">
        <Rect x={10} y={3} width={8} height={13} rx={4} fill={color} />
        <Path
          d="M6.5 13.5C6.5 17.642 9.858 21 14 21C18.142 21 21.5 17.642 21.5 13.5"
          stroke={color}
          strokeWidth={2.5}
          strokeLinecap="round"
        />
        <Path
          d="M14 21V25M10.5 25H17.5"
          stroke={color}
          strokeWidth={2.5}
          strokeLinecap="round"
        />
      </Svg>
    );
  }

  if (id === "gejala") {
    return (
      <Svg width={28} height={28} viewBox="0 0 28 28" fill="none">
        <Rect x={4} y={4} width={20} height={20} rx={6} stroke={color} strokeWidth={2.5} />
        <Path
          d="M9.5 14.5L12.5 17.5L18.5 11"
          stroke={color}
          strokeWidth={2.6}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </Svg>
    );
  }

  return (
    <Svg width={28} height={28} viewBox="0 0 28 28" fill="none">
      <Path
        d="M14 3L23 6.8V13.4C23 19.1 19.16 23.72 14 25C8.84 23.72 5 19.1 5 13.4V6.8L14 3Z"
        fill={color}
        fillOpacity={0.18}
        stroke={color}
        strokeWidth={2.4}
        strokeLinejoin="round"
      />
      <Path
        d="M10.5 14.2L13 16.7L18 11.5"
        stroke={color}
        strokeWidth={2.5}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </Svg>
  );
}

function InfoBadgeIcon({ color }) {
  return (
    <Svg width={18} height={18} viewBox="0 0 20 20" fill="none">
      <Circle cx={10} cy={10} r={8.5} stroke={color} strokeWidth={1.8} />
      <Path d="M10 9V14" stroke={color} strokeWidth={2} strokeLinecap="round" />
      <Circle cx={10} cy={6.2} r={1.1} fill={color} />
    </Svg>
  );
}

function FeatureStepCard({ item, isActive, onPress, reduceMotion }) {
  const scaleAnim = useRef(new Animated.Value(1)).current;

  function animateScale(toValue) {
    if (reduceMotion) {
      scaleAnim.setValue(toValue);
      return;
    }
    Animated.spring(scaleAnim, {
      toValue,
      friction: 6,
      tension: 180,
      useNativeDriver: true,
    }).start();
  }

  return (
    <Animated.View style={[s.stepCardWrap, { transform: [{ scale: scaleAnim }] }]}>
      <Pressable
        onPressIn={() => animateScale(0.96)}
        onPressOut={() => animateScale(1)}
        onPress={onPress}
        accessibilityRole="button"
        accessibilityLabel={`${item.step}. ${item.subtitle}`}
        accessibilityState={{ selected: isActive }}
        style={[
          s.stepCard,
          isActive && { borderColor: item.accent, borderBottomColor: item.accent },
        ]}
      >
        <View style={[s.stepIconBox, { backgroundColor: item.tint }]}>
          <StepIcon id={item.id} color={item.accent} />
        </View>
        <View style={s.stepTextCol}>
          <View style={s.stepHeaderRow}>
            <View style={[s.stepBadge, { backgroundColor: item.tint }]}>
              <Text style={[s.stepBadgeText, { color: item.accent }]}>{item.badge}</Text>
            </View>
          </View>
          <Text style={s.stepTitle}>{item.step}</Text>
          <Text style={s.stepSub}>{item.subtitle}</Text>
        </View>
      </Pressable>
    </Animated.View>
  );
}

function DotIndicator({ index, activeIndex, onSelect, label, reduceMotion }) {
  const anim = useRef(new Animated.Value(index === activeIndex ? 1 : 0)).current;

  useEffect(() => {
    const target = index === activeIndex ? 1 : 0;
    if (reduceMotion) {
      anim.setValue(target);
      return;
    }
    Animated.spring(anim, {
      toValue: target,
      friction: 7,
      tension: 140,
      useNativeDriver: true,
    }).start();
  }, [activeIndex, index, reduceMotion, anim]);

  const scaleX = anim.interpolate({
    inputRange: [0, 1],
    outputRange: [1, 2.2],
  });
  const opacity = anim.interpolate({
    inputRange: [0, 1],
    outputRange: [0.35, 1],
  });

  return (
    <Pressable
      onPress={() => onSelect(index)}
      accessibilityRole="button"
      accessibilityLabel={`Lihat ${label}`}
      accessibilityState={{ selected: index === activeIndex }}
      style={s.dotHitTarget}
    >
      <Animated.View
        style={[
          s.dot,
          {
            backgroundColor: index === activeIndex ? PALETTE.sky : PALETTE.muted,
            opacity,
            transform: [{ scaleX }],
          },
        ]}
      />
    </Pressable>
  );
}

export default function HomeScreen({ rekap, onStart }) {
  const [activeStep, setActiveStep] = useState(0);
  const [reduceMotion, setReduceMotion] = useState(false);
  const carouselRef = useRef(null);
  const entranceAnim = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    let mounted = true;
    AccessibilityInfo.isReduceMotionEnabled()
      .then((enabled) => {
        if (mounted) setReduceMotion(Boolean(enabled));
      })
      .catch(() => {});

    const sub = AccessibilityInfo.addEventListener?.("reduceMotionChanged", (enabled) => {
      setReduceMotion(Boolean(enabled));
    });

    return () => {
      mounted = false;
      sub?.remove?.();
    };
  }, []);

  useEffect(() => {
    if (reduceMotion) {
      entranceAnim.setValue(1);
      return;
    }
    Animated.spring(entranceAnim, {
      toValue: 1,
      friction: 8,
      tension: 65,
      useNativeDriver: true,
    }).start();
  }, [reduceMotion, entranceAnim]);

  function handleSelectStep(idx) {
    setActiveStep(idx);
    carouselRef.current?.scrollTo({ x: idx * SNAP_INTERVAL, animated: !reduceMotion });
  }

  function handleScrollEnd(event) {
    const offsetX = event.nativeEvent.contentOffset.x;
    const nextIdx = Math.round(offsetX / SNAP_INTERVAL);
    const clamped = Math.max(0, Math.min(FITUR_LANGKAH.length - 1, nextIdx));
    if (clamped !== activeStep) {
      setActiveStep(clamped);
    }
  }

  const totalSesi = rekap?.total ?? 0;
  const heroTranslateY = entranceAnim.interpolate({
    inputRange: [0, 1],
    outputRange: [18, 0],
  });

  return (
    <ScrollView
      style={s.screen}
      contentContainerStyle={s.content}
      showsVerticalScrollIndicator={false}
    >
      {/* Top Brand Bar + Session Stats Pill */}
      <View style={s.topBar}>
        <View style={s.brandPill}>
          <View style={s.brandDot} />
          <Text style={s.brandText}>TriaBatuk</Text>
        </View>

        {totalSesi > 0 && (
          <View
            style={s.statsPill}
            accessible
            accessibilityRole="text"
            accessibilityLabel={`Ringkasan sesi: ${totalSesi} skrining selesai`}
          >
            <Text style={s.statsNum}>{totalSesi}</Text>
            <Text style={s.statsLabel}>skrining sesi ini</Text>
          </View>
        )}
      </View>

      {/* Playful Sky-Blue Hero Card */}
      <Animated.View
        style={[
          s.heroCard,
          {
            opacity: entranceAnim,
            transform: [{ translateY: heroTranslateY }],
          },
        ]}
      >
        <View style={s.bubbleTopRight} />
        <View style={s.bubbleBottomLeft} />

        <View style={s.mascotWrap}>
          <HeroMascotIllustration />
        </View>

        <Text style={s.heroTitle}>Skrining Awal{"\n"}Batuk TB</Text>
        <Text style={s.heroSub}>
          Rekam suara batuk dan cek 9 gejala klinis untuk triase risiko awal berbasis AI dalam 1 menit.
        </Text>
      </Animated.View>

      {/* 3-Step Interactive Feature Preview */}
      <View style={s.sectionHeader}>
        <Text style={s.sectionTitle}>Cara Kerja 3 Langkah</Text>
        <Text style={s.sectionHint}>Geser atau ketuk</Text>
      </View>

      <ScrollView
        ref={carouselRef}
        horizontal
        showsHorizontalScrollIndicator={false}
        decelerationRate="fast"
        snapToInterval={SNAP_INTERVAL}
        snapToAlignment="start"
        contentContainerStyle={s.carouselContent}
        onMomentumScrollEnd={handleScrollEnd}
      >
        {FITUR_LANGKAH.map((item, idx) => (
          <FeatureStepCard
            key={item.id}
            item={item}
            isActive={activeStep === idx}
            reduceMotion={reduceMotion}
            onPress={() => handleSelectStep(idx)}
          />
        ))}
      </ScrollView>

      {/* Animated Dot Indicators */}
      <View style={s.dotsRow}>
        {FITUR_LANGKAH.map((item, idx) => (
          <DotIndicator
            key={item.id}
            index={idx}
            activeIndex={activeStep}
            onSelect={handleSelectStep}
            label={item.step}
            reduceMotion={reduceMotion}
          />
        ))}
      </View>

      {/* Tactile 3D CTA Button */}
      <View style={s.ctaWrap}>
        <TactileButton
          title="Mulai Skrining Sekarang"
          onPress={onStart}
          variant="success"
          accessibilityLabel="Mulai Skrining Sekarang"
          style={s.ctaBtn}
        />
      </View>

      {/* Medical Disclaimer Note */}
      <View
        style={s.disclaimerBox}
        accessible
        accessibilityRole="text"
        accessibilityLabel="Catatan medis: Bukan pengganti diagnosis medis"
      >
        <InfoBadgeIcon color={PALETTE.muted} />
        <Text style={s.disclaimerText}>
          Alat triase awal berbasis AI. Bukan pengganti diagnosis medis dokter atau pemeriksaan laboratorium.
        </Text>
      </View>
    </ScrollView>
  );
}

const s = StyleSheet.create({
  screen: {
    flex: 1,
    backgroundColor: PALETTE.bg,
  },
  content: {
    paddingTop: 14,
    paddingBottom: 32,
  },
  topBar: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: HORIZONTAL_PAD,
    marginBottom: 14,
  },
  brandPill: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: PALETTE.white,
    paddingVertical: 7,
    paddingHorizontal: 14,
    borderRadius: 999,
    borderWidth: 2,
    borderBottomWidth: 3,
    borderColor: PALETTE.border,
  },
  brandDot: {
    width: 10,
    height: 10,
    borderRadius: 5,
    backgroundColor: PALETTE.sky,
    marginRight: 8,
  },
  brandText: {
    fontSize: 15,
    fontWeight: "800",
    color: PALETTE.ink,
    letterSpacing: -0.2,
  },
  statsPill: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: "#DCFCE7",
    paddingVertical: 6,
    paddingHorizontal: 12,
    borderRadius: 999,
    borderWidth: 2,
    borderColor: "#86EFAC",
    gap: 6,
  },
  statsNum: {
    fontSize: 14,
    fontWeight: "900",
    color: "#15803D",
    fontVariant: ["tabular-nums"],
  },
  statsLabel: {
    fontSize: 12,
    fontWeight: "700",
    color: "#166534",
  },
  heroCard: {
    marginHorizontal: HORIZONTAL_PAD,
    backgroundColor: PALETTE.sky,
    borderRadius: 26,
    paddingHorizontal: 22,
    paddingTop: 18,
    paddingBottom: 24,
    borderWidth: 2,
    borderBottomWidth: 6,
    borderColor: PALETTE.skyDark,
    overflow: "hidden",
  },
  bubbleTopRight: {
    position: "absolute",
    top: -28,
    right: -24,
    width: 110,
    height: 110,
    borderRadius: 55,
    backgroundColor: "rgba(255,255,255,0.18)",
  },
  bubbleBottomLeft: {
    position: "absolute",
    bottom: -34,
    left: -26,
    width: 96,
    height: 96,
    borderRadius: 48,
    backgroundColor: "rgba(255,255,255,0.14)",
  },
  mascotWrap: {
    alignItems: "center",
    justifyContent: "center",
    marginBottom: 8,
  },
  heroTitle: {
    fontSize: 30,
    lineHeight: 36,
    fontWeight: "900",
    color: PALETTE.white,
    textAlign: "center",
    letterSpacing: -0.5,
  },
  heroSub: {
    fontSize: 14,
    lineHeight: 21,
    fontWeight: "600",
    color: "rgba(255,255,255,0.95)",
    textAlign: "center",
    marginTop: 8,
  },
  sectionHeader: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: HORIZONTAL_PAD,
    marginTop: 22,
    marginBottom: 10,
  },
  sectionTitle: {
    fontSize: 17,
    fontWeight: "800",
    color: PALETTE.ink,
  },
  sectionHint: {
    fontSize: 12,
    fontWeight: "700",
    color: PALETTE.muted,
  },
  carouselContent: {
    paddingHorizontal: HORIZONTAL_PAD,
    gap: CARD_GAP,
  },
  stepCardWrap: {
    width: CARD_WIDTH,
  },
  stepCard: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: PALETTE.white,
    borderRadius: 20,
    padding: 16,
    minHeight: 96,
    borderWidth: 2,
    borderBottomWidth: 5,
    borderColor: PALETTE.border,
  },
  stepIconBox: {
    width: 56,
    height: 56,
    borderRadius: 16,
    alignItems: "center",
    justifyContent: "center",
    marginRight: 14,
  },
  stepTextCol: {
    flex: 1,
  },
  stepHeaderRow: {
    flexDirection: "row",
    marginBottom: 4,
  },
  stepBadge: {
    paddingHorizontal: 8,
    paddingVertical: 2,
    borderRadius: 8,
  },
  stepBadgeText: {
    fontSize: 11,
    fontWeight: "800",
  },
  stepTitle: {
    fontSize: 16,
    fontWeight: "800",
    color: PALETTE.ink,
  },
  stepSub: {
    fontSize: 13,
    lineHeight: 18,
    fontWeight: "500",
    color: PALETTE.muted,
    marginTop: 2,
  },
  dotsRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    marginTop: 8,
    gap: 4,
  },
  dotHitTarget: {
    minWidth: 44,
    minHeight: 44,
    alignItems: "center",
    justifyContent: "center",
  },
  dot: {
    width: 8,
    height: 8,
    borderRadius: 4,
  },
  ctaWrap: {
    paddingHorizontal: HORIZONTAL_PAD,
    marginTop: 6,
  },
  ctaBtn: {
    width: "100%",
  },
  disclaimerBox: {
    flexDirection: "row",
    alignItems: "center",
    marginHorizontal: HORIZONTAL_PAD,
    marginTop: 14,
    paddingVertical: 10,
    paddingHorizontal: 14,
    borderRadius: 14,
    backgroundColor: PALETTE.white,
    borderWidth: 1.5,
    borderColor: PALETTE.border,
    gap: 10,
  },
  disclaimerText: {
    flex: 1,
    fontSize: 12,
    lineHeight: 17,
    fontWeight: "600",
    color: PALETTE.muted,
  },
});
