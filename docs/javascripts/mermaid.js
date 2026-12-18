function getMermaidThemeConfig() {
  const isDark = document.body?.getAttribute("data-md-color-scheme") === "slate";
  if (isDark) {
    return {
      startOnLoad: false,
      securityLevel: "loose",
      theme: "base",
      themeVariables: {
        darkMode: true,
        background: "#161b22",
        primaryColor: "#1e293b",
        primaryTextColor: "#e6edf3",
        primaryBorderColor: "#6e9eff",
        lineColor: "#8b949e",
        secondaryColor: "#161b22",
        tertiaryColor: "#0d1117",
        fontFamily: "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        fontSize: "14px",
      },
    };
  }
  return {
    startOnLoad: false,
    securityLevel: "loose",
    theme: "base",
    themeVariables: {
      darkMode: false,
      background: "#f8fafc",
      primaryColor: "#ffffff",
      primaryTextColor: "#0f172a",
      primaryBorderColor: "#94a3b8",
      lineColor: "#475569",
      secondaryColor: "#f1f5f9",
      tertiaryColor: "#ffffff",
      fontFamily: "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
      fontSize: "14px",
    },
  };
}

let mermaidRenderQueue = Promise.resolve();

function renderMermaidDiagrams() {
  if (typeof window.mermaid === "undefined") {
    return;
  }
  mermaidRenderQueue = mermaidRenderQueue.then(async () => {
    const containers = Array.from(document.querySelectorAll("pre.mermaid, div.mermaid"));
    if (!containers.length) {
      return;
    }
    const validNodes = [];
    for (const node of containers) {
      let src = node.dataset.mermaidSrc;
      if (!src) {
        const codeEl = node.querySelector("code");
        src = (codeEl ? codeEl.textContent : node.textContent) || "";
        src = src.trim();
        if (!src) {
          continue;
        }
        node.dataset.mermaidSrc = src;
      }
      node.removeAttribute("data-processed");
      node.textContent = src;
      validNodes.push(node);
    }
    if (!validNodes.length) {
      return;
    }
    window.mermaid.initialize(getMermaidThemeConfig());
    try {
      await window.mermaid.run({ nodes: validNodes });
    } catch (_err) {
      // Keep raw diagram source visible if Mermaid rejects a diagram on navigation
    }
  });
}

if (typeof document$ !== "undefined") {
  document$.subscribe(renderMermaidDiagrams);
} else {
  window.addEventListener("DOMContentLoaded", renderMermaidDiagrams);
}

const schemeObserver = new MutationObserver((mutations) => {
  for (const m of mutations) {
    if (m.attributeName === "data-md-color-scheme") {
      renderMermaidDiagrams();
      break;
    }
  }
});

if (document.body) {
  schemeObserver.observe(document.body, {
    attributes: true,
    attributeFilter: ["data-md-color-scheme"],
  });
}
