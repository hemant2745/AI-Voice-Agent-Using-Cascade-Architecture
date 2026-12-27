"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";

export type ColorTheme = "light" | "dark";

interface ThemeContextValue {
  theme: ColorTheme;
  mounted: boolean;
  setTheme: (next: ColorTheme) => void;
  toggleTheme: () => void;
}

const STORAGE_KEY = "cv_theme";

const ThemeContext = createContext<ThemeContextValue | null>(null);

function applyDomTheme(next: ColorTheme) {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  if (next === "dark") {
    root.classList.add("dark");
  } else {
    root.classList.remove("dark");
  }
}

export function ThemeProvider({ children }: { children: React.ReactNode }) {
  const [theme, setThemeState] = useState<ColorTheme>("light");
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    let resolved: ColorTheme = "light";
    try {
      const saved = window.localStorage.getItem(STORAGE_KEY);
      if (saved === "dark" || saved === "light") {
        resolved = saved;
      } else if (
        window.matchMedia &&
        window.matchMedia("(prefers-color-scheme: dark)").matches
      ) {
        resolved = "dark";
      }
    } catch {
      resolved = "light";
    }
    setThemeState(resolved);
    applyDomTheme(resolved);
    setMounted(true);
  }, []);

  const setTheme = useCallback((next: ColorTheme) => {
    setThemeState(next);
    applyDomTheme(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // ignore storage failures in private windows
    }
  }, []);

  const toggleTheme = useCallback(() => {
    setThemeState((prev) => {
      const next: ColorTheme = prev === "dark" ? "light" : "dark";
      applyDomTheme(next);
      try {
        window.localStorage.setItem(STORAGE_KEY, next);
      } catch {
        // ignore storage failures
      }
      return next;
    });
  }, []);

  return (
    <ThemeContext.Provider value={{ theme, mounted, setTheme, toggleTheme }}>
      {children}
    </ThemeContext.Provider>
  );
}

export function useTheme() {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error("useTheme must be used within a ThemeProvider");
  }
  return ctx;
}
