import { useEffect, useRef, useState } from "react";
import {
  AccessibilityInfo,
  Animated,
  Easing,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from "react-native";
import Svg, { Circle, Path } from "react-native-svg";
import { MicWaveIllustration } from "../components/Illustrations";
import TactileButton from "../components/TactileButton";
import WaveformVisualizer from "../components/WaveformVisualizer";
import { WARNA } from "../theme";

function formatDetik(totalDetik = 0) {
  const safe = Math.max(0, Math.floor(Number(totalDetik) || 0));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function InfoSvg({ color = "#0284C7" }) {
  return (
    <Svg width={18} height={18} viewBox="0 0 24 24" fill="none">
      <Circle cx={12} cy={12} r={10} stroke={color} strokeWidth={2.2} />
      <Path d="M12 11v5" stroke={color} strokeWidth={2.4} strokeLinecap="round" />
      <Circle cx={12} cy={7.5} r={1.3} fill={color} />
    </Svg>
  );
}

function CheckSvg({ color = "#15803D" }) {
  return (
    <Svg width={15} height={15} viewBox="0 0 24 24" fill="none">
      <Path
        d="M5 13l4 4L19 7"
        stroke={color}
        strokeWidth={2.8}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </Svg>
  );
}

export default function RecordScreen({
  recording,
  audioUri,
  detik = 0,
  error = "",
  rekap = { total: 0, hijau: 0, kuning: 0, merah: 0 },
  onToggleRekam,
  onNext,
}) {
  const isRecording = Boolean(recording);
  const hasAudio = Boolean(audioUri && !isRecording);

  const [reduceMotion, setReduceMotion] = useState(false);

  // Pulsing concentric rings for active recording
  const ring1Scale = useRef(new Animated.Value(1)).current;
  const ring1Opacity = useRef(new Animated.Value(0)).current;
  const ring2Scale = useRef(new Animated.Value(1)).current;
  const ring2Opacity = useRef(new Animated.Value(0)).current;

  // Recording dot pulse & badge pop
  const dotOpacity = useRef(new Animated.Value(1)).current;
  const badgeScale = useRef(new Animated.Value(1)).current;

  // Mic button press feedback
  const micScale = useRef(new Animated.Value(1)).current;

  // Tip pill & summary entrance
  const tipFloat = useRef(new Animated.Value(0)).current;
  const summaryAnim = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    let mounted = true;
    AccessibilityInfo.isReduceMotionEnabled()
      .then((enabled) => {
        if (mounted) setReduceMotion(Boolean(enabled));
      })
      .catch(() => {});
    return () => {
      mounted = false;
    };
  }, []);

  // Entrance animations for tip pill and bento summary
  useEffect(() => {
    if (reduceMotion) {
      summaryAnim.setValue(1);
      return;
    }
    Animated.spring(summaryAnim, {
      toValue: 1,
      friction: 7,
      tension: 50,
      useNativeDriver: true,
    }).start();

    const tipLoop = Animated.loop(
      Animated.sequence([
        Animated.timing(tipFloat, {
          toValue: -3,
          duration: 1600,
          easing: Easing.inOut(Easing.sin),
          useNativeDriver: true,
        }),
        Animated.timing(tipFloat, {
          toValue: 0,
          duration: 1600,
          easing: Easing.inOut(Easing.sin),
          useNativeDriver: true,
        }),
      ])
    );
    tipLoop.start();
    return () => tipLoop.stop();
  }, [reduceMotion, summaryAnim, tipFloat]);

  // Status badge spring pop when state changes
  useEffect(() => {
    if (reduceMotion) return;
    badgeScale.setValue(0.92);
    Animated.spring(badgeScale, {
      toValue: 1,
      friction: 6,
      tension: 90,
      useNativeDriver: true,
    }).start();
  }, [isRecording, hasAudio, reduceMotion, badgeScale]);

  // Concentric ring pulse while recording
  useEffect(() => {
    if (!isRecording || reduceMotion) {
      ring1Scale.setValue(1);
      ring1Opacity.setValue(0);
      ring2Scale.setValue(1);
      ring2Opacity.setValue(0);
      dotOpacity.setValue(1);
      return;
    }

    const createRingLoop = (scaleVal, opacityVal, delayMs) =>
      Animated.loop(
        Animated.sequence([
          Animated.delay(delayMs),
          Animated.parallel([
            Animated.timing(scaleVal, {
              toValue: 1.55,
              duration: 1400,
              easing: Easing.out(Easing.cubic),
              useNativeDriver: true,
            }),
            Animated.sequence([
              Animated.timing(opacityVal, {
                toValue: 0.45,
                duration: 200,
                useNativeDriver: true,
              }),
              Animated.timing(opacityVal, {
                toValue: 0,
                duration: 1200,
                easing: Easing.out(Easing.quad),
                useNativeDriver: true,
              }),
            ]),
          ]),
          Animated.parallel([
            Animated.timing(scaleVal, { toValue: 1, duration: 0, useNativeDriver: true }),
            Animated.timing(opacityVal, { toValue: 0, duration: 0, useNativeDriver: true }),
          ]),
        ])
      );

    const loop1 = createRingLoop(ring1Scale, ring1Opacity, 0);
    const loop2 = createRingLoop(ring2Scale, ring2Opacity, 650);
    const dotLoop = Animated.loop(
      Animated.sequence([
        Animated.timing(dotOpacity, { toValue: 0.25, duration: 450, useNativeDriver: true }),
        Animated.timing(dotOpacity, { toValue: 1, duration: 450, useNativeDriver: true }),
      ])
    );

    loop1.start();
    loop2.start();
    dotLoop.start();

    return () => {
      loop1.stop();
      loop2.stop();
      dotLoop.stop();
    };
  }, [isRecording, reduceMotion, ring1Scale, ring1Opacity, ring2Scale, ring2Opacity, dotOpacity]);

  const handleMicPressIn = () => {
    Animated.spring(micScale, {
      toValue: 0.94,
      friction: 7,
      tension: 120,
      useNativeDriver: true,
    }).start();
  };

  const handleMicPressOut = () => {
    Animated.spring(micScale, {
      toValue: 1,
      friction: 6,
      tension: 100,
      useNativeDriver: true,
    }).start();
  };

  const statusConfig = isRecording
    ? {
        label: "Merekam Suara Batuk...",
        bg: "#FEE2E2",
        border: "#FCA5A5",
        fg: "#B91C1C",
      }
    : hasAudio
    ? {
        label: "Rekaman Siap",
        bg: "#DCFCE7",
        border: "#86EFAC",
        fg: "#15803D",
      }
    : {
        label: "Siap Merekam",
        bg: "#E0F2FE",
        border: "#BAE6FD",
        fg: "#0369A1",
      };

  const accentPrimary = WARNA.sky || WARNA.cyan || "#1CB0F6";
  const accentDanger = WARNA.red || "#FF4B4B";
  const accentSuccess = WARNA.green || "#58CC02";
  const cardBorder = WARNA.border || "#DCE8F5";

  const ringColor = isRecording ? accentDanger : accentPrimary;

  const summaryItems = [
    { key: "total", label: "Total", value: rekap?.total ?? 0, bg: "#EEF4FF", fg: WARNA.indigo || "#1D4ED8", border: "#C7D2FE" },
    { key: "hijau", label: "Hijau", value: rekap?.hijau ?? 0, bg: "#DCFCE7", fg: "#15803D", border: "#BBF7D0" },
    { key: "kuning", label: "Kuning", value: rekap?.kuning ?? 0, bg: "#FEF3C7", fg: "#B45309", border: "#FDE68A" },
    { key: "merah", label: "Merah", value: rekap?.merah ?? 0, bg: "#FEE2E2", fg: "#B91C1C", border: "#FECACA" },
  ];

  return (
    <ScrollView
      style={[styles.screen, { backgroundColor: WARNA.ice || "#F0F7FF" }]}
      contentContainerStyle={styles.scrollContent}
      showsVerticalScrollIndicator={false}
    >
      {/* Top Step 1 of 3 Progress Header */}
      <View style={styles.progressHeader}>
        <View style={styles.progressLabelRow}>
          <Text style={styles.stepTitle}>Langkah 1 dari 3</Text>
          <Text style={styles.stepSubtitle}>Rekam Batuk</Text>
        </View>
        <View
          style={[styles.progressTrack, { backgroundColor: cardBorder }]}
          accessibilityRole="progressbar"
          accessibilityValue={{ min: 1, max: 3, now: 1 }}
        >
          <View
            style={[
              styles.progressFill,
              { width: "33.3%", backgroundColor: accentSuccess },
            ]}
          />
        </View>
      </View>

      {/* Main Tactile Recording Studio Card */}
      <View
        style={[
          styles.studioCard,
          {
            backgroundColor: WARNA.white || "#FFFFFF",
            borderColor: isRecording ? "#FCA5A5" : hasAudio ? "#86EFAC" : cardBorder,
          },
        ]}
      >
        {/* Animated Status Badge */}
        <Animated.View
          style={[
            styles.statusBadge,
            {
              backgroundColor: statusConfig.bg,
              borderColor: statusConfig.border,
              transform: [{ scale: badgeScale }],
            },
          ]}
        >
          {isRecording ? (
            <Animated.View
              style={[
                styles.liveDot,
                { backgroundColor: statusConfig.fg, opacity: dotOpacity },
              ]}
            />
          ) : hasAudio ? (
            <CheckSvg color={statusConfig.fg} />
          ) : (
            <View style={[styles.idleDot, { backgroundColor: statusConfig.fg }]} />
          )}
          <Text style={[styles.statusText, { color: statusConfig.fg }]}>
            {statusConfig.label}
          </Text>
        </Animated.View>

        {/* Concentric Pulsing Rings + Tactile Mic Button */}
        <View style={styles.micStage}>
          <Animated.View
            pointerEvents="none"
            style={[
              styles.pulseRing,
              {
                borderColor: ringColor,
                backgroundColor: ringColor,
                opacity: ring1Opacity,
                transform: [{ scale: ring1Scale }],
              },
            ]}
          />
          <Animated.View
            pointerEvents="none"
            style={[
              styles.pulseRing,
              {
                borderColor: ringColor,
                backgroundColor: ringColor,
                opacity: ring2Opacity,
                transform: [{ scale: ring2Scale }],
              },
            ]}
          />

          <Animated.View style={{ transform: [{ scale: micScale }] }}>
            <Pressable
              onPress={onToggleRekam}
              onPressIn={handleMicPressIn}
              onPressOut={handleMicPressOut}
              accessibilityRole="button"
              accessibilityLabel={
                isRecording
                  ? "Hentikan rekaman batuk"
                  : hasAudio
                  ? "Rekam ulang batuk"
                  : "Mulai rekam batuk"
              }
              style={[
                styles.micSquircle,
                {
                  backgroundColor: isRecording
                    ? "#FFF1F2"
                    : hasAudio
                    ? "#F0FDF4"
                    : "#F0F9FF",
                  borderColor: isRecording
                    ? accentDanger
                    : hasAudio
                    ? accentSuccess
                    : accentPrimary,
                },
              ]}
            >
              <MicWaveIllustration
                active={isRecording}
                isRecording={isRecording}
                hasAudio={hasAudio}
              />
            </Pressable>
          </Animated.View>
        </View>

        {/* Tabular-nums Timer */}
        <Text
          style={[
            styles.timerText,
            { color: isRecording ? accentDanger : WARNA.ink || "#0F172A" },
          ]}
          accessibilityLabel={`Durasi rekaman ${detik} detik`}
        >
          {formatDetik(detik)}
        </Text>

        {/* Live Waveform Visualizer */}
        <View style={styles.waveWrapper}>
          <WaveformVisualizer
            isRecording={isRecording}
            hasAudio={hasAudio}
            height={54}
          />
        </View>

        {/* Error Message */}
        {!!error && (
          <View style={styles.errorBox}>
            <Text style={styles.errorText}>{error}</Text>
          </View>
        )}

        {/* Tactile Controls */}
        <View style={styles.controlsStack}>
          <TactileButton
            title={
              isRecording
                ? "Hentikan Rekaman"
                : hasAudio
                ? "Rekam Ulang"
                : "Mulai Rekam Batuk"
            }
            variant={isRecording ? "danger" : hasAudio ? "secondary" : "primary"}
            onPress={onToggleRekam}
            accessibilityLabel={
              isRecording
                ? "Hentikan rekaman suara batuk"
                : hasAudio
                ? "Rekam ulang suara batuk"
                : "Mulai rekam suara batuk"
            }
          />

          {hasAudio && (
            <TactileButton
              title="Lanjut Isi Gejala →"
              variant="success"
              onPress={onNext}
              accessibilityLabel="Lanjut ke langkah pengisian gejala"
            />
          )}
        </View>
      </View>

      {/* Helpful Animated Tip Pill */}
      <Animated.View
        style={[
          styles.tipPill,
          {
            backgroundColor: "#E0F2FE",
            borderColor: "#BAE6FD",
            transform: [{ translateY: tipFloat }],
          },
        ]}
      >
        <InfoSvg color="#0284C7" />
        <Text style={styles.tipText}>Rekam 3–10 detik di tempat tenang</Text>
      </Animated.View>

      {/* Compact Session Summary Bento Cards */}
      <Animated.View
        style={[
          styles.summarySection,
          {
            opacity: summaryAnim,
            transform: [
              {
                translateY: summaryAnim.interpolate({
                  inputRange: [0, 1],
                  outputRange: [12, 0],
                }),
              },
            ],
          },
        ]}
      >
        <Text style={styles.summaryHeading}>Ringkasan Sesi</Text>
        <View style={styles.bentoRow}>
          {summaryItems.map((item) => (
            <View
              key={item.key}
              style={[
                styles.bentoCard,
                { backgroundColor: item.bg, borderColor: item.border },
              ]}
            >
              <Text style={[styles.bentoNum, { color: item.fg }]}>
                {item.value}
              </Text>
              <Text style={[styles.bentoLbl, { color: item.fg }]}>
                {item.label}
              </Text>
            </View>
          ))}
        </View>
      </Animated.View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  screen: {
    flex: 1,
  },
  scrollContent: {
    paddingHorizontal: 20,
    paddingTop: 14,
    paddingBottom: 32,
  },
  progressHeader: {
    marginBottom: 16,
  },
  progressLabelRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 8,
  },
  stepTitle: {
    fontSize: 13,
    fontWeight: "800",
    color: WARNA.ink || "#0F172A",
    letterSpacing: 0.3,
  },
  stepSubtitle: {
    fontSize: 13,
    fontWeight: "700",
    color: WARNA.muted || "#64748B",
  },
  progressTrack: {
    height: 12,
    borderRadius: 999,
    overflow: "hidden",
  },
  progressFill: {
    height: "100%",
    borderRadius: 999,
  },
  studioCard: {
    borderRadius: 26,
    borderWidth: 2,
    borderBottomWidth: 5,
    paddingHorizontal: 20,
    paddingVertical: 22,
    alignItems: "center",
  },
  statusBadge: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    paddingHorizontal: 14,
    paddingVertical: 7,
    borderRadius: 999,
    borderWidth: 1.5,
    marginBottom: 18,
  },
  liveDot: {
    width: 9,
    height: 9,
    borderRadius: 999,
  },
  idleDot: {
    width: 8,
    height: 8,
    borderRadius: 999,
  },
  statusText: {
    fontSize: 13,
    fontWeight: "800",
  },
  micStage: {
    width: 140,
    height: 140,
    alignItems: "center",
    justifyContent: "center",
    marginBottom: 12,
  },
  pulseRing: {
    position: "absolute",
    width: 108,
    height: 108,
    borderRadius: 36,
    borderWidth: 2,
  },
  micSquircle: {
    width: 108,
    height: 108,
    borderRadius: 34,
    borderWidth: 2.5,
    borderBottomWidth: 6,
    alignItems: "center",
    justifyContent: "center",
  },
  timerText: {
    fontSize: 40,
    fontWeight: "800",
    fontVariant: ["tabular-nums"],
    letterSpacing: 1,
    marginBottom: 12,
  },
  waveWrapper: {
    width: "100%",
    paddingVertical: 8,
    marginBottom: 14,
    alignItems: "center",
  },
  errorBox: {
    width: "100%",
    backgroundColor: "#FEE2E2",
    borderColor: "#FCA5A5",
    borderWidth: 1.5,
    borderRadius: 14,
    paddingVertical: 10,
    paddingHorizontal: 12,
    marginBottom: 14,
  },
  errorText: {
    color: "#B91C1C",
    fontSize: 13,
    fontWeight: "700",
    textAlign: "center",
  },
  controlsStack: {
    width: "100%",
    gap: 12,
  },
  tipPill: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 8,
    marginTop: 16,
    paddingVertical: 10,
    paddingHorizontal: 16,
    borderRadius: 999,
    borderWidth: 1.5,
    alignSelf: "center",
  },
  tipText: {
    fontSize: 13,
    fontWeight: "700",
    color: "#0369A1",
  },
  summarySection: {
    marginTop: 20,
  },
  summaryHeading: {
    fontSize: 14,
    fontWeight: "800",
    color: WARNA.muted || "#64748B",
    marginBottom: 10,
    textTransform: "uppercase",
    letterSpacing: 0.6,
  },
  bentoRow: {
    flexDirection: "row",
    gap: 8,
  },
  bentoCard: {
    flex: 1,
    borderRadius: 16,
    borderWidth: 1.5,
    borderBottomWidth: 3,
    paddingVertical: 12,
    paddingHorizontal: 6,
    alignItems: "center",
  },
  bentoNum: {
    fontSize: 22,
    fontWeight: "800",
    fontVariant: ["tabular-nums"],
  },
  bentoLbl: {
    fontSize: 11,
    fontWeight: "700",
    marginTop: 2,
  },
});
