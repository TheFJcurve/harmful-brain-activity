import { useEffect, useState } from "react";

export type ThemeChoice = "system" | "light" | "dark";

const STORAGE_KEY = "eeg-theme";
const THEME_CHANGED = "theme-changed";
const prefersDark = matchMedia("(prefers-color-scheme: dark)");
const narrowScreen = matchMedia("(max-width: 900px)");

export function savedTheme(): ThemeChoice {
  const choice = localStorage.getItem(STORAGE_KEY);
  return choice === "light" || choice === "dark" ? choice : "system";
}

function applyTheme() {
  const choice = savedTheme();
  document.documentElement.dataset.theme = choice === "system" ? (prefersDark.matches ? "dark" : "light") : choice;
  dispatchEvent(new Event(THEME_CHANGED));
}

export function chooseTheme(choice: ThemeChoice) {
  if (choice === "system") localStorage.removeItem(STORAGE_KEY);
  else localStorage.setItem(STORAGE_KEY, choice);
  applyTheme();
}

prefersDark.addEventListener("change", applyTheme);
applyTheme();

export function useTheme() {
  const [theme, setTheme] = useState(document.documentElement.dataset.theme);
  useEffect(() => {
    const update = () => setTheme(document.documentElement.dataset.theme);
    addEventListener(THEME_CHANGED, update);
    return () => removeEventListener(THEME_CHANGED, update);
  }, []);
  return theme;
}

export function useNarrow() {
  const [narrow, setNarrow] = useState(narrowScreen.matches);
  useEffect(() => {
    const update = () => setNarrow(narrowScreen.matches);
    narrowScreen.addEventListener("change", update);
    return () => narrowScreen.removeEventListener("change", update);
  }, []);
  return narrow;
}

export function token(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
}
