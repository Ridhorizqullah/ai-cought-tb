import { useEffect, useMemo, useRef, useState } from "react";
import { AccessibilityInfo, Animated, Easing, StyleSheet, View } from "react-native";
import { WARNA } from "../theme";

// Deterministic organic wave profile for idle/ready state
const READY_PROFILE = [
  0.28, 0.45, 0.65, 0.4, 0.82, 0.95, 0.6, 0.78, 0.92,
  0.55, 0.85, 0.7, 0.96, 0.62, 0.48, 0.72, 0.42, 0.3,
];

const BAR_COUNT = 18;
const BASELINE_SCALE = 0.16;

export default function WaveformVisualizer({
  isRecording = false,
  hasAudio = false,
  height = 56,
  activeColor,
  readyColor,
  idleColor,
  style,
}) {
  const [reduceMotion, setReduceMotion] = useState(false);

  const scales = useRef(
    Array.from({ length: BAR_COUNT }, () => new Animated.Value(BASELINE_SCALE))
  ).current;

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

  // Precomputed per-bar rhythmic parameters so bars dance organically without Math.random in render
  const barConfigs = useMemo(
    () =>
      Array.from({ length: BAR_COUNT }, (_, idx) => {
        const centerDist = Math.abs(idx - (BAR_COUNT - 1) / 2) / ((BAR_COUNT - 1) / 2);
        const maxPeak = 0.95 - centerDist * 0.25;
        const minDip = 0.22 + (idx % 3) * 0.06;
        const duration = 260 + (idx % 5) * 65;
        const delay = (idx * 55) % 320;
        return { maxPeak, minDip, duration, delay };
      }),
    []
  );

  useEffect(() => {
    const runningAnims = [];

    if (isRecording) {
      if (reduceMotion) {
        scales.forEach((anim, idx) => {
          anim.setValue(READY_PROFILE[idx % READY_PROFILE.length]);
        });
        return;
      }

      scales.forEach((anim, idx) => {
        const { maxPeak, minDip, duration, delay } = barConfigs[idx];
        const loop = Animated.loop(
          Animated.sequence([
            Animated.delay(delay),
            Animated.timing(anim, {
              toValue: maxPeak,
              duration,
              easing: Easing.inOut(Easing.sin),
              useNativeDriver: true,
            }),
            Animated.timing(anim, {
              toValue: minDip,
              duration: duration + 40,
              easing: Easing.inOut(Easing.sin),
              useNativeDriver: true,
            }),
          ])
        );
        loop.start();
        runningAnims.push(loop);
      });
    } else if (hasAudio) {
      // Gentle static wave for playback-ready state
      const animations = scales.map((anim, idx) =>
        Animated.spring(anim, {
          toValue: READY_PROFILE[idx % READY_PROFILE.length],
          friction: 7,
          tension: 60,
          useNativeDriver: true,
        })
      );
      const parallel = Animated.parallel(animations);
      parallel.start();
      runningAnims.push(parallel);
    } else {
      // Calm baseline when empty
      const animations = scales.map((anim) =>
        Animated.timing(anim, {
          toValue: BASELINE_SCALE,
          duration: 220,
          easing: Easing.out(Easing.quad),
          useNativeDriver: true,
        })
      );
      const parallel = Animated.parallel(animations);
      parallel.start();
      runningAnims.push(parallel);
    }

    return () => {
      runningAnims.forEach((a) => a.stop());
    };
  }, [isRecording, hasAudio, reduceMotion, scales, barConfigs]);

  const barColor = isRecording
    ? activeColor || WARNA.red || "#FF4B4B"
    : hasAudio
    ? readyColor || WARNA.green || "#58CC02"
    : idleColor || WARNA.border || "#CBD5E1";

  return (
    <View
      style={[styles.container, { height }, style]}
      accessibilityRole="progressbar"
      accessibilityLabel={
        isRecording
          ? "Gelombang suara aktif sedang merekam"
          : hasAudio
          ? "Gelombang rekaman batuk siap"
          : "Gelombang suara kosong"
      }
    >
      {scales.map((scaleY, idx) => (
        <Animated.View
          key={idx}
          style={[
            styles.bar,
            {
              height,
              backgroundColor: barColor,
              transform: [{ scaleY }],
            },
          ]}
        />
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 5,
    paddingHorizontal: 8,
  },
  bar: {
    width: 6,
    borderRadius: 999,
  },
});
