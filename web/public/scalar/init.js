const randomBytes = (count) => crypto.getRandomValues(new Uint8Array(count));
const hex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
const urlSafe = (bytes) => btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const exampleApiKey = `eeg_${hex(randomBytes(4))}_${urlSafe(randomBytes(32))}`;
const exampleSessionToken = urlSafe(randomBytes(32));

const configuration = {
  url: "/openapi.json",
  telemetry: false,
  agent: { disabled: true },
  showDeveloperTools: "never",
  hideClientButton: true,
  hideTestRequestButton: true,
  persistAuth: false,
  theme: "default",
  customFetch: (input, init) => fetch(input, { ...init, credentials: "omit" }),
  authentication: {
    preferredSecurityScheme: "ApiKey",
    securitySchemes: {
      ApiKey: { value: exampleApiKey },
      ViewerSession: { value: exampleSessionToken },
    },
  },
};

const appRoot = window.parent !== window ? window.parent.document.documentElement : null;
const appMode = () => (appRoot.dataset.theme === "dark" ? "dark" : "light");
const themeOptions = appRoot ? { forceDarkModeState: appMode(), hideDarkModeToggle: true } : {};

const reference = Scalar.createApiReference("#docs", { ...configuration, ...themeOptions });

const lightModeDeclarations = () => {
  const declarations = [];
  const walk = (rules) => {
    for (const rule of rules) {
      if (rule.cssRules && !rule.selectorText) walk(rule.cssRules);
      else if (rule.selectorText === ".light-mode") declarations.push(rule.style.cssText);
    }
  };
  const ownSheets = [...document.styleSheets].filter((sheet) => !sheet.href || sheet.href.startsWith(location.origin));
  for (const sheet of ownSheets) walk(sheet.cssRules);
  return declarations;
};
const lightenDarkCards = (attemptsLeft = 50) => {
  const declarations = lightModeDeclarations();
  if (!declarations.length) return attemptsLeft && setTimeout(() => lightenDarkCards(attemptsLeft - 1), 100);
  const style = document.createElement("style");
  style.textContent = `.light-mode .dark-mode { ${declarations.join(" ")} }`;
  document.head.append(style);
};

if (appRoot) {
  const shareLocation = () =>
    window.parent.history.replaceState(null, "", "#/docs" + (location.hash.length > 1 ? "/" + location.hash.slice(1) : ""));
  for (const method of ["pushState", "replaceState"]) {
    const original = history[method].bind(history);
    history[method] = (...args) => {
      original(...args);
      shareLocation();
    };
  }
  addEventListener("hashchange", shareLocation);
  let currentMode = appMode();
  let pendingUpdate;
  const showCurrentMode = () => {
    document.body.classList.toggle("dark-mode", currentMode === "dark");
    document.body.classList.toggle("light-mode", currentMode === "light");
  };
  const followApp = () => {
    if (appMode() === currentMode) return;
    currentMode = appMode();
    showCurrentMode();
    clearTimeout(pendingUpdate);
    pendingUpdate = setTimeout(
      () => reference.updateConfiguration({ ...configuration, forceDarkModeState: currentMode, hideDarkModeToggle: true }),
      250,
    );
  };
  new MutationObserver(followApp).observe(appRoot, { attributes: true, attributeFilter: ["data-theme"] });
  new MutationObserver(() => document.body.classList.contains(`${currentMode}-mode`) || showCurrentMode()).observe(
    document.body,
    { attributes: true, attributeFilter: ["class"] },
  );
  addEventListener("message", (event) => {
    if (event.source === window.parent && event.origin === location.origin) followApp();
  });
}

lightenDarkCards();
