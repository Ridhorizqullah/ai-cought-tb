import { useEffect, useRef, useState } from "react";
import {
  AccessibilityInfo,
  ActivityIndicator,
  Animated,
  Pressable,
  StyleSheet,
  Text,
  View,
} from "react-native";

import { RADIUS, WARNA } from "../theme";

const LIP_HEIGHT = 4;

const VARIANT_MAP = {
  primary: {
    bg: WARNA.sky,
    lip: WARNA.skyDark,
    border: WARNA.skyDark,
    text: WARNA.white,
  },
  secondary: {
    bg: WARNA.white,
    lip: WARNA.border,
    border: WARNA.border,
    text: WARNA.cobalt,
  },
  success: {
    bg: WARNA.green,
    lip: WARNA.greenDark,
    border: WARNA.greenDark,
    text: WARNA.white,
  },
  danger: {
    bg: WARNA.red,
    lip: WARNA.redDark,
    border: WARNA.redDark,
    text: WARNA.white,
  },
  ghost: {
    bg: "transparent",
    lip: "transparent",
    border: "transparent",
    text: WARNA.cobalt,
  },
};

export default function TactileButton({
  title,
  onPress,
  variant = "primary",
  disabled = false,
  loading = false,
  icon = null,
  style,
  accessibilityLabel,
}) {
  const translateY = useRef(new Animated.Value(0)).current;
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

  const palette = VARIANT_MAP[variant] || VARIANT_MAP.primary;
  const isDisabled = disabled || loading;
  const isGhost = variant === "ghost";

  const faceBg = isDisabled && !isGhost ? WARNA.disabled : palette.bg;
  const lipColor = isDisabled && !isGhost ? WARNA.disabledDark : palette.lip;
  const borderColor = isDisabled && !isGhost ? WARNA.disabledDark : palette.border;
  const textColor = isDisabled ? WARNA.muted : palette.text;

  function animatePress(pressed) {
    if (isDisabled || isGhost) return;
    const target = pressed ? LIP_HEIGHT : 0;
    if (reduceMotion) {
      translateY.setValue(target);
      return;
    }
    Animated.spring(translateY, {
      toValue: target,
      speed: 38,
      bounciness: 4,
      useNativeDriver: true,
    }).start();
  }

  return (
    <View style={[styles.wrapper, !isGhost && styles.tactilePadding, style]}>
      {!isGhost && (
        <View
          pointerEvents="none"
          style={[
            styles.lipBase,
            { backgroundColor: lipColor },
          ]}
        />
      )}
      <Pressable
        onPress={isDisabled ? undefined : onPress}
        onPressIn={() => animatePress(true)}
        onPressOut={() => animatePress(false)}
        disabled={isDisabled}
        accessibilityRole="button"
        accessibilityLabel={accessibilityLabel || title}
        accessibilityState={{ disabled: isDisabled, busy: loading }}
        style={styles.pressable}
      >
        <Animated.View
          style={[
            styles.face,
            {
              backgroundColor: faceBg,
              borderColor,
              borderWidth: isGhost ? 0 : 2,
              transform: [{ translateY: isGhost ? 0 : translateY }],
            },
          ]}
        >
          {loading ? (
            <ActivityIndicator size="small" color={textColor} />
          ) : (
            <View style={styles.contentRow}>
              {icon ? <View style={styles.iconWrap}>{icon}</View> : null}
              <Text style={[styles.title, { color: textColor }]} numberOfLines={1}>
                {title}
              </Text>
            </View>
          )}
        </Animated.View>
      </Pressable>
    </View>
  );
}

const styles = StyleSheet.create({
  wrapper: {
    position: "relative",
    minHeight: 48,
  },
  tactilePadding: {
    paddingBottom: LIP_HEIGHT,
  },
  lipBase: {
    position: "absolute",
    top: LIP_HEIGHT,
    left: 0,
    right: 0,
    bottom: 0,
    borderRadius: RADIUS.lg,
  },
  pressable: {
    minHeight: 48,
  },
  face: {
    minHeight: 48,
    borderRadius: RADIUS.lg,
    paddingHorizontal: 20,
    paddingVertical: 12,
    alignItems: "center",
    justifyContent: "center",
  },
  contentRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
  },
  iconWrap: {
    marginRight: 8,
  },
  title: {
    fontSize: 16,
    fontWeight: "800",
    letterSpacing: 0.2,
  },
});
