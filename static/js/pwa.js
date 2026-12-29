const $ = (id) => document.getElementById(id);
const buttons = document.querySelectorAll("[data-install]");
const standalone = matchMedia("(display-mode: standalone)");
const help = $("installHelp");
let promptEvent;
let installed = Boolean(navigator.standalone);

function renderInstall() {
  const zh = document.documentElement.lang.startsWith("zh");
  const label = zh ? "安装 OpenTracer" : "Install OpenTracer";
  for (const button of buttons) {
    button.hidden = installed || standalone.matches;
    if (!button.querySelector("svg")) button.textContent = label;
    button.title = label;
    button.setAttribute("aria-label", label);
  }
  $("installTitle").textContent = label;
  $("installClose").setAttribute("aria-label", zh ? "关闭" : "Close");
  $("installSecure").hidden = window.isSecureContext;
  $("installSecure").textContent = zh
    ? "请先通过 HTTPS 打开本站，手机才能安装应用并使用实时相机。"
    : "Open this site over HTTPS on your phone to install it and use the live camera.";
  $("installApple").textContent = zh
    ? "在 Safari 中轻点“分享” → “添加到主屏幕” → “添加”。"
    : "In Safari, tap Share → Add to Home Screen → Add.";
  $("installChrome").textContent = zh
    ? "打开浏览器菜单，选择“安装应用”或“添加到主屏幕”。"
    : "Open the browser menu and choose Install app or Add to Home screen.";
  $("installNote").textContent = zh
    ? "击球追踪（含实时相机和 MP4/MOV 视频逐帧分析）完全在本机运行，支持离线。非常见视频格式在连接本地服务器时会自动回退处理。"
    : "Shot Tracer (live camera and frame-by-frame MP4/MOV tracing) runs on your device and works offline. Unsupported video formats fall back to your local server when connected.";
}

window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  promptEvent = event;
});
window.addEventListener("appinstalled", () => {
  installed = true;
  promptEvent = null;
  renderInstall();
});

async function install() {
  if (promptEvent) {
    const current = promptEvent;
    promptEvent = null;
    try {
      await current.prompt();
      return;
    } catch { /* Prompt expired. Offer the browser's built-in install path. */ }
  }
  help.showModal();
}

for (const button of buttons) button.addEventListener("click", install);
help.addEventListener("keydown", (event) => event.stopPropagation());
standalone.addEventListener?.("change", renderInstall);
new MutationObserver(renderInstall).observe(document.documentElement, { attributeFilter: ["lang"] });
renderInstall();

if (window.isSecureContext && "serviceWorker" in navigator) {
  navigator.serviceWorker.register(new URL("../sw.js", import.meta.url), { updateViaCache: "none" }).catch((error) => {
    console.warn("OpenTracer offline shell unavailable", error);
  });
}
