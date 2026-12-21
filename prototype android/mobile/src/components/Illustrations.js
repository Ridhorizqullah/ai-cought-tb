import { useEffect, useRef, useState } from "react";
import { AccessibilityInfo, Animated, Easing, StyleSheet, View } from "react-native";
import Svg, { Circle, Ellipse, Path, Rect } from "react-native-svg";

import { WARNA } from "../theme";

function useReduceMotion() {
  const [reduceMotion, setReduceMotion] = useState(false);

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

  return reduceMotion;
}

export function HeroMascotIllustration({ size = 180 }) {
  const reduceMotion = useReduceMotion();
  const floatAnim = useRef(new Animated.Value(0)).current;
  const breathAnim = useRef(new Animated.Value(1)).current;

  useEffect(() => {
    if (reduceMotion) {
      floatAnim.setValue(0);
      breathAnim.setValue(1);
      return;
    }
    const loop = Animated.loop(
      Animated.parallel([
        Animated.sequence([
          Animated.timing(floatAnim, {
            toValue: -7,
            duration: 1600,
            easing: Easing.inOut(Easing.sin),
            useNativeDriver: true,
          }),
          Animated.timing(floatAnim, {
            toValue: 0,
            duration: 1600,
            easing: Easing.inOut(Easing.sin),
            useNativeDriver: true,
          }),
        ]),
        Animated.sequence([
          Animated.timing(breathAnim, {
            toValue: 1.04,
            duration: 1600,
            easing: Easing.inOut(Easing.sin),
            useNativeDriver: true,
          }),
          Animated.timing(breathAnim, {
            toValue: 1,
            duration: 1600,
            easing: Easing.inOut(Easing.sin),
            useNativeDriver: true,
          }),
        ]),
      ])
    );
    loop.start();
    return () => loop.stop();
  }, [reduceMotion, floatAnim, breathAnim]);

  return (
    <Animated.View
      style={[
        styles.center,
        {
          width: size,
          height: size,
          transform: [{ translateY: floatAnim }, { scale: breathAnim }],
        },
      ]}
    >
      <Svg width={size} height={size} viewBox="0 0 180 180">
        {/* Soft aura */}
        <Circle cx={90} cy={92} r={74} fill={WARNA.skySoft} />
        <Circle cx={90} cy={92} r={58} fill={WARNA.white} opacity={0.7} />

        {/* Sound wave arcs */}
        <Path
          d="M24 72 C14 84, 14 102, 24 114"
          stroke={WARNA.sky}
          strokeWidth={5}
          strokeLinecap="round"
          fill="none"
        />
        <Path
          d="M156 72 C166 84, 166 102, 156 114"
          stroke={WARNA.sky}
          strokeWidth={5}
          strokeLinecap="round"
          fill="none"
        />

        {/* Friendly lung/cloud mascot body */}
        <Path
          d="M84 42 L84 62 C70 54, 42 64, 38 92 C34 118, 48 136, 68 134 C80 133, 86 122, 86 106 L94 106 C94 122, 100 133, 112 134 C132 136, 146 118, 142 92 C138 64, 110 54, 96 62 L96 42 Z"
          fill={WARNA.sky}
          stroke={WARNA.cobalt}
          strokeWidth={4}
          strokeLinejoin="round"
        />
        {/* Trachea cap */}
        <Rect x={80} y={32} width={20} height={14} rx={7} fill={WARNA.green} stroke={WARNA.cobalt} strokeWidth={3} />

        {/* Expressive eyes & smile on central badge */}
        <Circle cx={90} cy={95} r={22} fill={WARNA.white} stroke={WARNA.cobalt} strokeWidth={3} />
        <Circle cx={82} cy={91} r={3.5} fill={WARNA.ink} />
        <Circle cx={98} cy={91} r={3.5} fill={WARNA.ink} />
        <Ellipse cx={77} cy={98} rx={3.5} ry={2} fill={WARNA.red} opacity={0.45} />
        <Ellipse cx={103} cy={98} rx={3.5} ry={2} fill={WARNA.red} opacity={0.45} />
        <Path
          d="M83 101 Q90 108 97 101"
          stroke={WARNA.ink}
          strokeWidth={3}
          strokeLinecap="round"
          fill="none"
        />

        {/* Sparkle accents */}
        <Path d="M36 42 L40 34 L44 42 L52 46 L44 50 L40 58 L36 50 L28 46 Z" fill={WARNA.amber} />
        <Circle cx={146} cy={46} r={5} fill={WARNA.green} />
      </Svg>
    </Animated.View>
  );
}

export function MicWaveIllustration({ active = false, isRecording = false, size = 120 }) {
  const recording = active || isRecording;
  const reduceMotion = useReduceMotion();
  const pulse1 = useRef(new Animated.Value(0)).current;
  const pulse2 = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    if (!recording || reduceMotion) {
      pulse1.setValue(0);
      pulse2.setValue(0);
      return;
    }

    const createPulse = (anim, delay) =>
      Animated.loop(
        Animated.sequence([
          Animated.delay(delay),
          Animated.timing(anim, {
            toValue: 1,
            duration: 1400,
            easing: Easing.out(Easing.ease),
            useNativeDriver: true,
          }),
          Animated.timing(anim, {
            toValue: 0,
            duration: 0,
            useNativeDriver: true,
          }),
        ])
      );

    const a1 = createPulse(pulse1, 0);
    const a2 = createPulse(pulse2, 700);
    a1.start();
    a2.start();
    return () => {
      a1.stop();
      a2.stop();
    };
  }, [recording, reduceMotion, pulse1, pulse2]);

  const ringStyle = (anim) => ({
    position: "absolute",
    width: size,
    height: size,
    borderRadius: size / 2,
    borderWidth: 3,
    borderColor: recording ? WARNA.red : WARNA.sky,
    opacity: anim.interpolate({ inputRange: [0, 1], outputRange: [0.55, 0] }),
    transform: [
      {
        scale: anim.interpolate({ inputRange: [0, 1], outputRange: [0.85, 1.35] }),
      },
    ],
  });

  const mainColor = recording ? WARNA.red : WARNA.sky;
  const mainDark = recording ? WARNA.redDark : WARNA.skyDark;

  return (
    <View style={[styles.center, { width: size * 1.3, height: size * 1.3 }]}>
      {recording && !reduceMotion && (
        <>
          <Animated.View style={ringStyle(pulse1)} />
          <Animated.View style={ringStyle(pulse2)} />
        </>
      )}
      <Svg width={size} height={size} viewBox="0 0 120 120">
        <Circle cx={60} cy={60} r={52} fill={recording ? WARNA.redSoft : WARNA.skySoft} />
        <Circle cx={60} cy={60} r={40} fill={mainColor} stroke={mainDark} strokeWidth={4} />
        {/* Microphone capsule */}
        <Rect x={50} y={34} width={20} height={32} rx={10} fill={WARNA.white} />
        <Path
          d="M42 56 C42 68, 78 68, 78 56"
          stroke={WARNA.white}
          strokeWidth={4.5}
          strokeLinecap="round"
          fill="none"
        />
        <Path d="M60 68 L60 80 M50 80 L70 80" stroke={WARNA.white} strokeWidth={4.5} strokeLinecap="round" />
      </Svg>
    </View>
  );
}

export function ZoneTrophyIllustration({ zona = "hijau", zone, size = 84 }) {
  const key = zone || zona || "hijau";
  const reduceMotion = useReduceMotion();
  const popAnim = useRef(new Animated.Value(reduceMotion ? 1 : 0.7)).current;

  useEffect(() => {
    if (reduceMotion) {
      popAnim.setValue(1);
      return;
    }
    popAnim.setValue(0.7);
    Animated.spring(popAnim, {
      toValue: 1,
      friction: 5,
      tension: 90,
      useNativeDriver: true,
    }).start();
  }, [key, reduceMotion, popAnim]);

  const palette =
    key === "merah"
      ? { bg: WARNA.redSoft, main: WARNA.red, dark: WARNA.redDark }
      : key === "kuning"
        ? { bg: WARNA.amberSoft, main: WARNA.amber, dark: WARNA.amberDark }
        : { bg: WARNA.greenSoft, main: WARNA.green, dark: WARNA.greenDark };

  return (
    <Animated.View style={[styles.center, { width: size, height: size, transform: [{ scale: popAnim }] }]}>
      <Svg width={size} height={size} viewBox="0 0 96 96">
        <Circle cx={48} cy={48} r={44} fill={palette.bg} />
        {/* Shield badge */}
        <Path
          d="M48 14 L76 24 L76 48 C76 66, 62 78, 48 84 C34 78, 20 66, 20 48 L20 24 Z"
          fill={palette.main}
          stroke={palette.dark}
          strokeWidth={4}
          strokeLinejoin="round"
        />
        {key === "hijau" && (
          <Path
            d="M35 49 L44 58 L62 38"
            stroke={WARNA.white}
            strokeWidth={6}
            strokeLinecap="round"
            strokeLinejoin="round"
            fill="none"
          />
        )}
        {key === "kuning" && (
          <>
            <Path d="M48 33 L48 52" stroke={WARNA.white} strokeWidth={6} strokeLinecap="round" />
            <Circle cx={48} cy={63} r={3.5} fill={WARNA.white} />
          </>
        )}
        {key === "merah" && (
          <>
            <Path d="M48 34 L48 60 M35 47 L61 47" stroke={WARNA.white} strokeWidth={6} strokeLinecap="round" />
          </>
        )}
      </Svg>
    </Animated.View>
  );
}

export function SymptomIcon({ name, active = false, size = 34 }) {
  const stroke = active ? WARNA.cobalt : WARNA.muted;
  const accent = active ? WARNA.sky : WARNA.border;
  const fillSoft = active ? WARNA.skySoft : WARNA.ice;

  function renderGlyph() {
    switch (name) {
      case "cough_productive":
        return (
          <>
            <Circle cx={16} cy={20} r={10} fill={fillSoft} stroke={stroke} strokeWidth={2.5} />
            <Circle cx={28} cy={14} r={3.5} fill={accent} />
            <Circle cx={31} cy={22} r={2.5} fill={accent} />
            <Path d="M12 20 Q16 25 21 20" stroke={stroke} strokeWidth={2.5} strokeLinecap="round" fill="none" />
          </>
        );
      case "haemoptysis":
        return (
          <>
            <Path
              d="M20 7 C20 7, 29 18, 29 24 C29 29, 25 33, 20 33 C15 33, 11 29, 11 24 C11 18, 20 7, 20 7 Z"
              fill={active ? WARNA.redSoft : fillSoft}
              stroke={active ? WARNA.red : stroke}
              strokeWidth={2.5}
            />
            <Path d="M17 24 C17 27, 19 28, 21 28" stroke={active ? WARNA.red : stroke} strokeWidth={2} strokeLinecap="round" fill="none" />
          </>
        );
      case "chestpain":
        return (
          <>
            <Path
              d="M20 32 C12 26, 8 21, 8 15 C8 11, 11 8, 15 8 C17.5 8, 19 9.5, 20 11 C21 9.5, 22.5 8, 25 8 C29 8, 32 11, 32 15 C32 21, 28 26, 20 32 Z"
              fill={fillSoft}
              stroke={stroke}
              strokeWidth={2.5}
              strokeLinejoin="round"
            />
            <Path d="M21 14 L18 20 L22 20 L19 26" stroke={active ? WARNA.amber : stroke} strokeWidth={2.2} strokeLinecap="round" strokeLinejoin="round" fill="none" />
          </>
        );
      case "shortbreath":
        return (
          <>
            <Path d="M7 15 Q14 11 20 15 T33 15" stroke={stroke} strokeWidth={2.5} strokeLinecap="round" fill="none" />
            <Path d="M7 22 Q14 18 20 22 T31 22" stroke={accent} strokeWidth={2.5} strokeLinecap="round" fill="none" />
            <Path d="M9 29 Q15 25 21 29 T29 29" stroke={stroke} strokeWidth={2.5} strokeLinecap="round" fill="none" />
          </>
        );
      case "fever":
        return (
          <>
            <Rect x={16} y={7} width={8} height={20} rx={4} fill={fillSoft} stroke={stroke} strokeWidth={2.5} />
            <Circle cx={20} cy={28} r={6} fill={active ? WARNA.amber : fillSoft} stroke={stroke} strokeWidth={2.5} />
            <Path d="M20 14 L20 28" stroke={active ? WARNA.red : stroke} strokeWidth={2.5} strokeLinecap="round" />
          </>
        );
      case "ngtsweats":
        return (
          <>
            <Path
              d="M24 9 C17 10, 12 16, 12 22 C12 28, 17 32, 23 32 C26 32, 29 31, 31 29 C25 29, 20 24, 20 18 C20 14, 22 11, 24 9 Z"
              fill={fillSoft}
              stroke={stroke}
              strokeWidth={2.5}
              strokeLinejoin="round"
            />
            <Circle cx={29} cy={13} r={2.5} fill={accent} />
            <Circle cx={32} cy={20} r={2} fill={accent} />
          </>
        );
      case "weightloss":
        return (
          <>
            <Rect x={9} y={9} width={22} height={22} rx={6} fill={fillSoft} stroke={stroke} strokeWidth={2.5} />
            <Path d="M20 14 L20 25 M15 21 L20 26 L25 21" stroke={active ? WARNA.cobalt : stroke} strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" fill="none" />
          </>
        );
      case "prev_tb":
        return (
          <>
            <Rect x={10} y={8} width={20} height={24} rx={4} fill={fillSoft} stroke={stroke} strokeWidth={2.5} />
            <Path d="M15 16 L25 16 M15 21 L25 21 M15 26 L21 26" stroke={stroke} strokeWidth={2.2} strokeLinecap="round" />
          </>
        );
      default:
        return <Circle cx={20} cy={20} r={11} fill={fillSoft} stroke={stroke} strokeWidth={2.5} />;
    }
  }

  return (
    <Svg width={size} height={size} viewBox="0 0 40 40">
      {renderGlyph()}
    </Svg>
  );
}

const styles = StyleSheet.create({
  center: {
    alignItems: "center",
    justifyContent: "center",
  },
});
