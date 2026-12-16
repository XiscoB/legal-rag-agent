/**
 * Two-state color-scheme toggle synchronized with <meta name="color-scheme">,
 * localStorage, and cross-tab storage events (Modern Web Guidance pattern).
 */

const STORAGE_KEY = "color-scheme";

function getSystemScheme() {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function getStoredScheme() {
  try {
    const val = localStorage.getItem(STORAGE_KEY);
    return val === "light" || val === "dark" ? val : null;
  } catch (_err) {
    return null;
  }
}

function getEffectiveScheme() {
  return getStoredScheme() ?? getSystemScheme();
}

function applyScheme(storedValue, buttonEl) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) {
    meta.content = storedValue ?? "light dark";
  }
  if (buttonEl) {
    const effective = storedValue ?? getSystemScheme();
    const isDark = effective === "dark";
    buttonEl.textContent = isDark ? "☀ Modo claro" : "☾ Modo oscuro";
    buttonEl.setAttribute(
      "aria-label",
      isDark ? "Cambiar a tema claro" : "Cambiar a tema oscuro",
    );
  }
}

export function initThemeToggle(buttonEl) {
  applyScheme(getStoredScheme(), buttonEl);

  if (buttonEl) {
    buttonEl.addEventListener("click", () => {
      const current = getEffectiveScheme();
      const target = current === "dark" ? "light" : "dark";
      const system = getSystemScheme();
      const nextStored = target === system ? null : target;
      try {
        if (nextStored === null) {
          localStorage.removeItem(STORAGE_KEY);
        } else {
          localStorage.setItem(STORAGE_KEY, nextStored);
        }
      } catch (_err) {
        // Apply in-memory even if storage is blocked
      }
      applyScheme(nextStored, buttonEl);
    });
  }

  window.addEventListener("storage", (evt) => {
    if (evt.key === STORAGE_KEY) {
      applyScheme(getStoredScheme(), buttonEl);
    }
  });
}
