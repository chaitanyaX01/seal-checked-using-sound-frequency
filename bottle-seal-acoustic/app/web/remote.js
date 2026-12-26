(() => {
  let ws = null;

  function connectWs() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws?role=remote`);
    ws.onclose = () => setTimeout(connectWs, 1200);
  }

  async function sendTrigger(action, btn) {
    if (navigator.vibrate) navigator.vibrate(30);
    btn.classList.add("pressed");
    setTimeout(() => btn.classList.remove("pressed"), 180);

    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "trigger", action, source: "remote" }));
      return;
    }
    try {
      await fetch("/api/trigger", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, source: "remote" }),
      });
    } catch { /* ignore */ }
  }

  document.querySelectorAll("[data-action]").forEach((btn) => {
    btn.addEventListener("click", () => sendTrigger(btn.dataset.action, btn));
  });

  connectWs();
})();
