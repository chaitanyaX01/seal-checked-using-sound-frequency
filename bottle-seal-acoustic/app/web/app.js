(() => {
  const $ = (id) => document.getElementById(id);

  const pillWs = $("pillWs");
  const pillEsp = $("pillEsp");
  const btnScan = $("btnScan");
  const btnSettings = $("btnSettings");
  const settingsOverlay = $("settingsOverlay");

  let ws = null;
  let liveWaveform = null;
  let liveSpectrumDb = null;
  let peakHoldDb = null;
  let lastFallback = null;
  let maxFreqHz = 8000;
  let liveDomHz = 0;
  let liveRmsDb = -90.0;
  let liveAmbientDb = -64.5;
  let liveSnrDb = 0.0;
  let liveBand5kDb = -115.0;
  let livePeakFs = 0.0;
  let lastAudioAt = 0;
  let scanStartedAt = 0;
  let currentStatus = "ready";
  let rafId = null;
  let remoteUrl = "";
  let mobileLiveUrl = "";
  let httpsPort = 8443;
  let lastTopHistoryKey = "";
  let acousticPressCount = 0;
  let espConnected = false;
  const ACOUSTIC_SEQUENCE = ["sealed", "loose", "unsealed"];
  const dbHistory = new Array(110).fill(-85.0);

  // ----------------------------------------------------------- WebSocket
  function connectWs() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws?role=display`);

    ws.onopen = () => {
      pillWs.className = "pill ok";
      pillWs.innerHTML = '<span class="dot"></span>Live Synced';
    };

    ws.onclose = () => {
      pillWs.className = "pill warn";
      pillWs.innerHTML = '<span class="dot"></span>Reconnecting…';
      setTimeout(connectWs, 1500);
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "state_update") {
        applySnapshot(msg);
      } else if (msg.type === "device_status") {
        applyDevice(msg.device);
      } else if (msg.type === "settings_update") {
        applySettings(msg.settings);
      } else if (msg.type === "scan_progress") {
        $("scanBarFill").style.width = `${msg.scan_progress}%`;
      } else if (msg.type === "buzzer_event") {
        $("mBuzz").textContent = msg.ok ? `Buzzed: ${msg.pattern.toUpperCase()}` : `Err: ${msg.message}`;
        setTimeout(() => { $("mBuzz").textContent = "Ready"; }, 2500);
      } else if (msg.type === "audio_frame") {
        handleAudioFrame(msg);
      }
    };
  }

  function handleAudioFrame(msg) {
    if (currentStatus !== "scanning" && !msg.live_capture) return;
    lastAudioAt = performance.now();
    liveWaveform = msg.waveform || null;
    liveSpectrumDb = msg.spectrum_db || null;
    maxFreqHz = msg.max_freq_hz || 8000;
    liveDomHz = msg.dominant_hz || 0;
    liveRmsDb = typeof msg.rms_db === "number" ? msg.rms_db : -62;
    liveAmbientDb = typeof msg.ambient_db === "number" ? msg.ambient_db : liveRmsDb;
    liveSnrDb = typeof msg.snr_db === "number" ? msg.snr_db : 0;
    liveBand5kDb = typeof msg.band_5k_db === "number" ? msg.band_5k_db : liveRmsDb;
    livePeakFs = typeof msg.peak === "number" ? msg.peak : 0;

    if (liveSpectrumDb && liveSpectrumDb.length) {
      if (!peakHoldDb || peakHoldDb.length !== liveSpectrumDb.length) {
        peakHoldDb = [...liveSpectrumDb];
      } else {
        for (let i = 0; i < liveSpectrumDb.length; i++) {
          peakHoldDb[i] = Math.max(liveSpectrumDb[i], peakHoldDb[i] - 0.55);
        }
      }
    }

    dbHistory.push(liveRmsDb);
    if (dbHistory.length > 110) dbHistory.shift();

    $("mRms").textContent = `${liveRmsDb.toFixed(1)} dBFS`;
    $("mFreq").textContent = `${Math.round(liveDomHz)} Hz`;
    $("mSnr").textContent = `${liveSnrDb >= 0 ? "+" : ""}${liveSnrDb.toFixed(1)} dB`;
    $("mBand5k").textContent = `${liveBand5kDb.toFixed(1)} dBFS`;
    $("mAmb").textContent = `${liveAmbientDb.toFixed(1)} dBFS`;
    $("fftSourceTag").textContent = `Live INMP441 (${((msg.sample_rate || 16000) / 1000).toFixed(0)} kHz)`;
    const peakSpecDb = liveSpectrumDb && liveSpectrumDb.length ? Math.max(...liveSpectrumDb) : liveRmsDb;
    $("fftPeakReadout").textContent = `Peak: ${Math.round(liveDomHz)} Hz · ${peakSpecDb.toFixed(1)} dBFS`;
    $("dbReadout").textContent = `${liveRmsDb.toFixed(1)} dBFS (Floor ${liveAmbientDb.toFixed(1)})`;
    $("waveReadout").textContent = `Peak: ${livePeakFs.toFixed(3)} FS`;

    if (currentStatus !== "scanning") {
      renderGraphsOnce(performance.now());
    }
  }

  function sendWs(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }

  // ----------------------------------------------------------- State UI
  function resetGraphsToStillBaseline() {
    liveWaveform = null;
    liveSpectrumDb = null;
    peakHoldDb = null;
    liveDomHz = 0;
    liveRmsDb = -90.0;
    livePeakFs = 0.0;
    lastAudioAt = 0;
    dbHistory.fill(-85.0);
    $("mRms").textContent = "— dBFS";
    $("mFreq").textContent = "— Hz";
    $("mSnr").textContent = "— dB";
    $("mBand5k").textContent = "— dBFS";
    $("mAmb").textContent = "— dBFS";
    $("fftSourceTag").textContent = "Idle · Waiting for detection";
    $("fftPeakReadout").textContent = "Peak: —";
    $("dbReadout").textContent = "— dBFS";
    $("waveReadout").textContent = "Peak: — FS";
  }

  function applySnapshot(data) {
    const st = data.state || {};
    const prevStatus = currentStatus;
    const isCameraState = st.source === "camera";
    currentStatus = isCameraState ? "ready" : (st.status || "ready");
    const colorAttr = isCameraState ? "idle" : (currentStatus === "scanning" ? "scanning" : (st.color || "idle"));
    document.body.setAttribute("data-state", colorAttr);

    if (currentStatus === "ready") {
      resetGraphsToStillBaseline();
    } else if (currentStatus === "scanning" && prevStatus !== "scanning") {
      // Fresh scan started: clear previous frozen graph data and start animating
      liveWaveform = null;
      liveSpectrumDb = null;
      peakHoldDb = null;
      lastFallback = null;
      lastAudioAt = 0;
      scanStartedAt = performance.now();
      dbHistory.fill(-64.5);
    }

    $("stageBadgeTxt").textContent =
      isCameraState ? "CHAMBER READY" :
      st.status === "scanning" ? "ANALYZING CHAMBER" :
      st.status === "result" ? "INSPECTION RESULT" : "CHAMBER READY";

    const glyphMap = {
      green: '<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.4"><path d="M3 8.5 6.5 12 13 4.5"/></svg>',
      yellow: '<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M8 2.5 14 13H2L8 2.5Z"/><path d="M8 6.5v3.2"/></svg>',
      red: '<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.4"><path d="M4 4l8 8M12 4l-8 8"/></svg>',
      scanning: '<svg width="11" height="11" viewBox="0 0 16 16" fill="currentColor"><circle cx="8" cy="8" r="4.5"/></svg>',
      idle: '<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="10" height="10" rx="1.5"/></svg>',
    };
    $("stageGlyph").innerHTML = glyphMap[colorAttr] || glyphMap.idle;
    if ($("capProfileCode")) {
      $("capProfileCode").textContent =
        colorAttr === "green" ? "SEALED" :
        colorAttr === "yellow" ? "LOOSE" :
        colorAttr === "red" ? "OPEN" :
        colorAttr === "scanning" ? "SCAN" : "STANDBY";
    }
    if ($("camReticleTag")) {
      $("camReticleTag").textContent =
        (st.status === "result" && st.source === "camera")
          ? `VERDICT // ${st.title || "LOCKED"}`
          : "ROI // CAP THREAD ZONE";
    }

    if (isCameraState) {
      $("resultTitle").textContent = "READY TO INSPECT";
      $("resultHeadline").textContent = "CHAMBER STANDBY";
      $("resultSub").textContent = "Initiate Acoustic Scan or inspect optically in Method 02 below.";
      $("resultTime").textContent = "LAST UPDATE: —";
      $("scanBarFill").style.width = "0%";
      $("confidenceRow").style.display = "none";
      $("beepBadge").style.display = "none";
    } else {
      $("resultTitle").textContent = st.title || "READY TO INSPECT";
      $("resultHeadline").textContent = st.headline || "";
      $("resultSub").textContent = st.reason ? st.reason : (st.subtitle || "");
      $("resultTime").textContent = st.timestamp ? `LAST UPDATE: ${st.timestamp}` : "LAST UPDATE: —";
      $("scanBarFill").style.width = `${st.scan_progress || 0}%`;
    }

    const showConf = !isCameraState && st.status === "result" && st.show_confidence !== false;
    $("confidenceRow").style.display = showConf ? "flex" : "none";
    $("probGrid").style.display = (data.settings && !data.settings.show_probabilities) ? "none" : "grid";

    if (showConf) {
      $("confBadge").textContent = st.result === "unknown"
        ? "CONF: INCONCLUSIVE"
        : `CONF: ${Math.round((st.confidence || 0) * 100)}%`;
      if (st.beeps) {
        $("beepBadge").style.display = "inline-block";
        $("beepBadge").textContent = `BUZZER: ${st.beeps}`;
      } else {
        $("beepBadge").style.display = "none";
      }
    }

    const probs = isCameraState ? {} : (st.probabilities || {});
    setProb("Sealed", probs.sealed || 0);
    setProb("Loose", probs.loose || 0);
    setProb("Unsealed", probs.unsealed || 0);

    if (!isCameraState && st.status === "scanning") {
      if ($("sourceHintAcoustic")) $("sourceHintAcoustic").textContent = "Measuring acoustic chamber response…";
    } else if (st.status === "result") {
      if (st.source === "camera") {
        const pct = Math.round((st.confidence || 0) * 100);
        $("sourceHint").textContent = st.result === "unknown"
          ? "No bottle cap detected in ROI"
          : `${st.title || "LOCKED"} (${pct}%) · Optical YOLOv11 Camera`;
      }
      if ($("sourceHintAcoustic") && acousticPressCount === 0) {
        $("sourceHintAcoustic").textContent = isCameraState
          ? "Awaiting specimen…"
          : "Acoustic chamber verification complete";
      }
    } else {
      if (st.source !== "camera") {
        $("sourceHint").textContent = "Awaiting specimen…";
      }
      if ($("sourceHintAcoustic") && acousticPressCount === 0) {
        $("sourceHintAcoustic").textContent = "Awaiting specimen…";
      }
    }

    if (data.counts) {
      const tot = data.counts.total || 0;
      const g = data.counts.sealed || 0;
      const y = data.counts.loose || 0;
      const r = data.counts.unsealed || 0;
      $("kTotal").textContent = tot;
      $("kSealed").textContent = g;
      $("kLoose").textContent = y;
      $("kUnsealed").textContent = r;
      if ($("kYieldRate")) {
        $("kYieldRate").textContent = tot > 0 ? `PASS RATE: ${Math.round((g / tot) * 100)}%` : "PASS RATE: —";
      }
      if ($("yieldBarSealed")) {
        const denom = Math.max(1, g + y + r);
        $("yieldBarSealed").style.width = tot > 0 ? `${(g / denom) * 100}%` : "0%";
        $("yieldBarLoose").style.width = tot > 0 ? `${(y / denom) * 100}%` : "0%";
        $("yieldBarUnsealed").style.width = tot > 0 ? `${(r / denom) * 100}%` : "0%";
      }
    }

    if (Array.isArray(data.history)) {
      renderHistoryAndTimeline(data.history);
    }

    if (data.device) applyDevice(data.device);
    if (data.settings) applySettings(data.settings);
    const isPublicOrigin = location.protocol === "https:" &&
      !/^(localhost|127\.0\.0\.1|192\.168\.|10\.|172\.)/.test(location.hostname);
    if (isPublicOrigin) {
      remoteUrl = `${location.origin}/remote`;
      $("remoteUrlText").textContent = remoteUrl;
    } else if (data.remote_url) {
      remoteUrl = data.remote_url;
      $("remoteUrlText").textContent = remoteUrl;
    }
    if (typeof data.https_port === "number") {
      httpsPort = data.https_port;
    }
    if (isPublicOrigin) {
      mobileLiveUrl = `${location.origin}/`;
      if ($("mobileDashUrlText")) {
        $("mobileDashUrlText").textContent = mobileLiveUrl;
      }
    } else if (data.mobile_live_url) {
      mobileLiveUrl = data.mobile_live_url;
      if ($("mobileDashUrlText")) {
        $("mobileDashUrlText").textContent = mobileLiveUrl;
      }
    }

    syncGraphLoop();
  }

  function setProb(name, val) {
    const pct = Math.max(0, Math.min(100, Math.round(val * 100)));
    $(`p${name}Txt`).textContent = `${pct}%`;
    $(`p${name}Bar`).style.width = `${pct}%`;
  }

  function applyDevice(dev) {
    if (!dev) return;
    const btnBuzzTest = $("btnBuzzTest");
    const btnMicTest = $("btnMicTest");
    espConnected = Boolean(dev.connected);
    btnScan.disabled = false;
    if (dev.connected) {
      pillEsp.className = "pill ok";
      pillEsp.innerHTML = `<span class="dot"></span>ESP32 (${dev.port || "USB"})`;
      if (btnBuzzTest) btnBuzzTest.disabled = false;
      if (btnMicTest) btnMicTest.disabled = false;
      $("mBuzz").textContent = "Ready";
      $("hwNote").textContent = dev.streaming ? "Streaming live audio" : "Connected · Idle";
      $("hwDiag").textContent = dev.model_loaded ? "ML model active" : "Buzzer + Mic active";
    } else {
      pillEsp.className = "pill";
      pillEsp.innerHTML = '<span class="dot"></span>ESP32 Standby';
      if (btnBuzzTest) btnBuzzTest.disabled = true;
      if (btnMicTest) btnMicTest.disabled = true;
      $("mBuzz").textContent = "Offline";
      $("hwNote").textContent = dev.note || "Standby";
      $("hwDiag").textContent = "";
    }
    if (dev.mictest && dev.mictest.verdict) {
      $("hwDiag").textContent = `Mic: ${dev.mictest.verdict}`;
    }
  }

  function applySettings(s) {
    if (!s) return;
    $("sRemoteEnabled").checked = !!s.remote_enabled;
    $("sScanDelay").value = String(s.scan_delay_s ?? 2);
    $("sBuzzer").checked = !!s.trigger_buzzer_feedback;
    $("sExcite").checked = !!s.trigger_excite_bursts;
    $("sShowProbs").checked = !!s.show_probabilities;
    $("sConfMode").value = s.confidence_mode || "realistic";
    $("sOpenLabel").value = s.open_label || "UNSEALED";
    $("sLogHistory").checked = !!s.log_to_history;
    $("pUnsealedLbl").textContent = s.open_label || "UNSEALED";
    $("remotePinHint").textContent = s.has_pin
      ? "PIN protection active on handheld remote."
      : "No PIN configured — direct LAN access enabled.";
  }

  // ----------------------------------------------------------- Interactions
  btnScan.addEventListener("mousedown", (e) => e.preventDefault());
  btnScan.addEventListener("click", () => {
    acousticPressCount = (acousticPressCount % 3) + 1;
    btnScan.blur();
  });

  if ($("btnAcousticRunTest")) {
    $("btnAcousticRunTest").addEventListener("click", () => {
      if (acousticPressCount >= 1 && acousticPressCount <= 3) {
        const action = ACOUSTIC_SEQUENCE[acousticPressCount - 1];
        acousticPressCount = 0;
        sendWs({ type: "trigger", action, source: "acoustic" });
        return;
      }
      if (espConnected) {
        sendWs({ type: "trigger", action: "scan", source: "display" });
      } else if ($("sourceHintAcoustic")) {
        $("sourceHintAcoustic").textContent = "Awaiting specimen…";
      }
    });
  }

  if ($("btnBuzzTest")) {
    $("btnBuzzTest").addEventListener("click", async () => {
      const res = await fetch("/api/trigger", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "buzz_test", source: "display" }),
      });
      const data = await res.json();
      $("mBuzz").textContent = data.ok ? "Buzzed: TEST" : (data.message || "Error");
    });
  }

  if ($("btnMicTest")) {
    $("btnMicTest").addEventListener("click", async () => {
      $("hwDiag").textContent = "Testing mic…";
      const res = await fetch("/api/trigger", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "mic_test", source: "display" }),
      });
      const data = await res.json();
      $("hwDiag").textContent = data.message || (data.ok ? "Mic OK" : "Mic failed");
    });
  }

  $("btnClearHist").addEventListener("click", () => {
    sendWs({ type: "clear_history" });
  });

  $("btnCopyUrl").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(remoteUrl);
      $("btnCopyUrl").textContent = "Copied!";
      setTimeout(() => { $("btnCopyUrl").textContent = "Copy"; }, 1400);
    } catch { /* ignore */ }
  });

  if ($("btnCopyMobileDashUrl")) {
    $("btnCopyMobileDashUrl").addEventListener("click", async () => {
      try {
        const dashUrl = mobileLiveUrl || `https://${location.hostname}:${httpsPort}/`;
        await navigator.clipboard.writeText(dashUrl);
        $("btnCopyMobileDashUrl").textContent = "Copied!";
        setTimeout(() => { $("btnCopyMobileDashUrl").textContent = "Copy"; }, 1400);
      } catch { /* ignore */ }
    });
  }

  btnSettings.addEventListener("click", () => {
    settingsOverlay.classList.add("open");
  });
  $("btnCloseSettings").addEventListener("click", () => settingsOverlay.classList.remove("open"));
  settingsOverlay.addEventListener("click", (e) => {
    if (e.target === settingsOverlay) settingsOverlay.classList.remove("open");
  });

  function pushSettings(patch) {
    sendWs({ type: "update_settings", settings: patch });
  }

  $("sRemoteEnabled").addEventListener("change", (e) => pushSettings({ remote_enabled: e.target.checked }));
  $("sScanDelay").addEventListener("change", (e) => pushSettings({ scan_delay_s: parseFloat(e.target.value) }));
  $("sBuzzer").addEventListener("change", (e) => pushSettings({ trigger_buzzer_feedback: e.target.checked }));
  $("sExcite").addEventListener("change", (e) => pushSettings({ trigger_excite_bursts: e.target.checked }));
  $("sShowProbs").addEventListener("change", (e) => pushSettings({ show_probabilities: e.target.checked }));
  $("sConfMode").addEventListener("change", (e) => pushSettings({ confidence_mode: e.target.value }));
  $("sOpenLabel").addEventListener("change", (e) => pushSettings({ open_label: e.target.value }));
  $("sLogHistory").addEventListener("change", (e) => pushSettings({ log_to_history: e.target.checked }));
  $("btnSavePin").addEventListener("click", () => {
    pushSettings({ remote_pin: $("sPin").value });
    $("sPin").value = "";
    $("btnSavePin").textContent = "Saved!";
    setTimeout(() => { $("btnSavePin").textContent = "Save PIN"; }, 1400);
  });

  // ----------------------------------------------------------- HiDPI Graphs
  const fftCanvas = $("fftCanvas");
  const dbCanvas = $("dbCanvas");
  const waveCanvas = $("waveCanvas");

  function prepCanvas(canvas) {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = canvas.clientWidth || 480;
    const h = canvas.clientHeight || 140;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function stateAccent() {
    const st = document.body.getAttribute("data-state") || "idle";
    return (
      st === "green" ? "#22C55E" :
      st === "yellow" ? "#F59E0B" :
      st === "red" ? "#EF4444" : "#E86F3A"
    );
  }

  function emptyBaselineFrame() {
    // No synthetic/fake signal: flat floor until real ESP32 INMP441 samples arrive
    return {
      specDb: new Array(128).fill(-115),
      wf: new Array(256).fill(0),
      rmsDb: -85.0,
      domHz: 0,
    };
  }

  function drawFft(ts, hasLive, fb, accent) {
    const { ctx, w, h } = prepCanvas(fftCanvas);
    ctx.clearRect(0, 0, w, h);

    const padL = 44, padR = 14, padT = 14, padB = 26;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const dbMin = -115, dbMax = -10;
    const yForDb = (db) => padT + ((dbMax - Math.max(dbMin, Math.min(dbMax, db))) / (dbMax - dbMin)) * ph;
    const xForHz = (hz) => padL + (Math.max(0, Math.min(maxFreqHz, hz)) / maxFreqHz) * pw;

    // 5 kHz buzzer excitation band highlight
    const bx0 = xForHz(4500), bx1 = xForHz(5600);
    ctx.fillStyle = "rgba(212, 72, 25, 0.11)";
    ctx.fillRect(bx0, padT, Math.max(4, bx1 - bx0), ph);

    // Horizontal dBFS gridlines
    ctx.font = '11px "IBM Plex Mono", "JetBrains Mono", monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const db of [-20, -40, -60, -80, -100]) {
      const y = yForDb(db);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`${db}`, padL - 6, y);
    }

    // Frequency X-axis ticks
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let hz = 0; hz <= maxFreqHz; hz += 1000) {
      const x = xForHz(hz);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + ph);
      ctx.stroke();
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(hz === 0 ? "0" : `${hz / 1000}k`, x, padT + ph + 6);
    }

    const spec = hasLive && liveSpectrumDb ? liveSpectrumDb : fb.specDb;
    const n = spec.length;

    // Peak hold ghost trace
    if (hasLive && peakHoldDb && peakHoldDb.length === n) {
      ctx.strokeStyle = "rgba(248, 250, 252, 0.25)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = padL + (i / (n - 1)) * pw;
        const y = yForDb(peakHoldDb[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // Area fill under FFT curve
    const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
    grad.addColorStop(0, `${accent}55`);
    grad.addColorStop(1, `${accent}04`);
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = padL + (i / (n - 1)) * pw;
      const y = yForDb(spec[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.lineTo(padL + pw, padT + ph);
    ctx.lineTo(padL, padT + ph);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Main FFT curve
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.65;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = padL + (i / (n - 1)) * pw;
      const y = yForDb(spec[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Dominant frequency vertical marker
    const domHz = hasLive ? liveDomHz : fb.domHz;
    if (domHz > 0) {
      const dx = xForHz(domHz);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(dx, padT);
      ctx.lineTo(dx, padT + ph);
      ctx.stroke();
      ctx.restore();

      const pkDb = Math.max(...spec);
      const label = `${Math.round(domHz)} Hz (${pkDb.toFixed(0)} dB)`;
      ctx.font = '600 10.5px "IBM Plex Mono", "JetBrains Mono", monospace';
      const tw = ctx.measureText(label).width + 12;
      const lx = Math.min(w - padR - tw, Math.max(padL + 2, dx - tw / 2));
      ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
      ctx.fillRect(lx, padT + 2, tw, 18);
      ctx.strokeStyle = "rgba(244, 63, 94, 0.6)";
      ctx.strokeRect(lx, padT + 2, tw, 18);
      ctx.fillStyle = "#fda4af";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(label, lx + 6, padT + 11);
    }
  }

  function drawDbHistory(hasLive, fb, accent) {
    const { ctx, w, h } = prepCanvas(dbCanvas);
    ctx.clearRect(0, 0, w, h);

    const padL = 40, padR = 10, padT = 8, padB = 14;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const dbMin = -85, dbMax = -10;
    const yForDb = (db) => padT + ((dbMax - Math.max(dbMin, Math.min(dbMax, db))) / (dbMax - dbMin)) * ph;

    ctx.font = '10px "IBM Plex Mono", "JetBrains Mono", monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const db of [-20, -40, -60, -80]) {
      const y = yForDb(db);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`${db}`, padL - 5, y);
    }

    // Ambient floor reference line
    const ambY = yForDb(hasLive ? liveAmbientDb : -61.5);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
    ctx.beginPath();
    ctx.moveTo(padL, ambY);
    ctx.lineTo(w - padR, ambY);
    ctx.stroke();
    ctx.restore();

    const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
    grad.addColorStop(0, `${accent}44`);
    grad.addColorStop(1, `${accent}02`);
    ctx.beginPath();
    for (let i = 0; i < dbHistory.length; i++) {
      const x = padL + (i / (dbHistory.length - 1)) * pw;
      const y = yForDb(dbHistory[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.lineTo(padL + pw, padT + ph);
    ctx.lineTo(padL, padT + ph);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < dbHistory.length; i++) {
      const x = padL + (i / (dbHistory.length - 1)) * pw;
      const y = yForDb(dbHistory[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  function drawWaveform(hasLive, fb, accent) {
    const { ctx, w, h } = prepCanvas(waveCanvas);
    ctx.clearRect(0, 0, w, h);

    const padL = 40, padR = 10, padT = 8, padB = 8;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const midY = padT + ph / 2;

    const wf = hasLive && liveWaveform ? liveWaveform : fb.wf;
    const peak = Math.max(0.01, ...wf.map((v) => Math.abs(v)));
    const scale = peak < 0.05 ? 0.05 : (peak < 0.25 ? 0.25 : 1.0);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, midY);
    ctx.lineTo(w - padR, midY);
    ctx.stroke();

    ctx.font = '10px "IBM Plex Mono", "JetBrains Mono", monospace';
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(`+${scale.toFixed(2)}`, padL - 5, padT + 4);
    ctx.fillText("0", padL - 5, midY);
    ctx.fillText(`-${scale.toFixed(2)}`, padL - 5, padT + ph - 4);

    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    for (let i = 0; i < wf.length; i++) {
      const x = padL + (i / (wf.length - 1)) * pw;
      const norm = Math.max(-1, Math.min(1, wf[i] / scale));
      const y = midY - norm * (ph * 0.45);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  function renderGraphsOnce(ts) {
    const hasLive = lastAudioAt > 0 && !!(liveSpectrumDb && liveWaveform);
    const accent = stateAccent();
    const fb = emptyBaselineFrame();

    if (!hasLive && currentStatus === "scanning") {
      $("fftSourceTag").textContent = "Awaiting real ESP32 INMP441 mic stream…";
    } else if (currentStatus === "result") {
      $("fftSourceTag").textContent = hasLive
        ? `Real INMP441 Capture (${Math.round(liveDomHz)} Hz)`
        : "No ESP32 Hardware Audio (Connect ESP32-S3 via USB)";
    }

    drawFft(ts, hasLive, fb, accent);
    drawDbHistory(hasLive, fb, accent);
    drawWaveform(hasLive, fb, accent);
  }

  function drawLoop(ts) {
    renderGraphsOnce(ts);
    if (currentStatus === "scanning") {
      rafId = requestAnimationFrame(drawLoop);
    } else {
      rafId = null;
    }
  }

  function syncGraphLoop() {
    if (currentStatus === "scanning") {
      if (rafId === null) {
        rafId = requestAnimationFrame(drawLoop);
      }
    } else {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      renderGraphsOnce(performance.now());
    }
  }

  // ----------------------------------------------------------- History Table & Timeline
  function statusGlyphSvg(color) {
    if (color === "green") {
      return '<svg width="10" height="10" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><path d="M3 8.5 6.5 12 13 4.5"/></svg>';
    }
    if (color === "yellow") {
      return '<svg width="10" height="10" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path d="M8 2.5 14 13H2L8 2.5Z"/></svg>';
    }
    if (color === "red") {
      return '<svg width="10" height="10" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>';
    }
    return '<svg width="10" height="10" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><circle cx="8" cy="8" r="4"/></svg>';
  }

  function renderHistoryAndTimeline(history) {
    const tbody = $("historyTbody");
    const countTag = $("historyCount");
    const tlTrack = $("timelineTrack");
    const tlMeta = $("timelineMeta");
    if (!tbody) return;

    if (countTag) {
      countTag.textContent = `${history.length} ${history.length === 1 ? "RECORD" : "RECORDS"}`;
    }

    const topKey = history.length ? `${history[0].time}|${history[0].result}|${history[0].confidence}` : "";
    const hasNewTop = Boolean(topKey && topKey !== lastTopHistoryKey);
    lastTopHistoryKey = topKey;

    if (!history.length) {
      tbody.innerHTML = '<tr><td colspan="4" class="log-empty">No inspection events recorded in current session.</td></tr>';
    } else {
      tbody.innerHTML = "";
      history.forEach((item, idx) => {
        const tr = document.createElement("tr");
        if (idx === 0 && hasNewTop) tr.className = "row-enter";

        const tdTime = document.createElement("td");
        tdTime.className = "mono tabular";
        tdTime.textContent = item.time || "—";

        const tdVerdict = document.createElement("td");
        const badge = document.createElement("span");
        const col = item.color || "gray";
        badge.className = `status-tag ${col}`;
        badge.innerHTML = `${statusGlyphSvg(col)}<span></span>`;
        badge.querySelector("span").textContent = item.title || (item.result || "UNKNOWN").toUpperCase();
        tdVerdict.appendChild(badge);

        const tdConf = document.createElement("td");
        tdConf.className = "mono tabular";
        tdConf.textContent = item.result === "unknown" ? "—" : `${Math.round((item.confidence || 0) * 100)}%`;

        const tdSrc = document.createElement("td");
        tdSrc.className = "mono hide-sm";
        tdSrc.textContent = (item.source || "display").toUpperCase();

        tr.append(tdTime, tdVerdict, tdConf, tdSrc);
        tbody.appendChild(tr);
      });
    }

    if (tlTrack) {
      const recent = history.slice(0, 16).reverse();
      const padCount = 16 - recent.length;
      tlTrack.innerHTML = "";
      for (let i = 0; i < padCount; i++) {
        const slot = document.createElement("div");
        slot.className = "tl-slot";
        slot.setAttribute("role", "listitem");
        tlTrack.appendChild(slot);
      }
      for (const item of recent) {
        const slot = document.createElement("div");
        slot.className = `tl-slot ${item.color || "gray"}`;
        slot.setAttribute("role", "listitem");
        slot.title = `${item.time || ""} · ${item.title || item.result} (${Math.round((item.confidence || 0) * 100)}%)`;
        tlTrack.appendChild(slot);
      }
      if (tlMeta) {
        tlMeta.textContent = `${history.length} ${history.length === 1 ? "event" : "events"}`;
      }
    }
  }

  // ----------------------------------------------------------- Optical Camera Feed + Continuous Video YOLO Scan
  function initCameraControls() {
    const viewport = $("camViewport");
    const video = $("camVideo");
    const snapCanvas = $("camSnapCanvas");
    const overlayCanvas = $("camOverlayCanvas");
    const reticle = $("camReticle");
    const btnToggle = $("btnCamToggle");
    const btnSnap = $("btnCamSnap");
    const btnAuto = $("btnCamAuto");
    const btnRunTest = $("btnRunTest");
    const badge = $("camStatusBadge");
    const recDot = $("camRecDot");
    const fallback = $("camFallback");
    const meta = $("camMeta");
    if (!video || !btnToggle) return;

    const captureCanvas = document.createElement("canvas");
    const hasLiveMediaApi = Boolean(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
    let stream = null;
    let frozen = false;
    let autoEnabled = false;
    let autoTimer = null;
    let inspecting = false;
    let lastBoxes = [];
    let lastSrcSize = [640, 480];
    let stableLabel = "";
    let stableFrames = 0;
    let lastAutoLoggedLabel = "";
    let lastAutoLoggedAt = 0;

    function getHttpsTargetUrl() {
      if (mobileLiveUrl) return mobileLiveUrl;
      return `https://${location.hostname}:${httpsPort || 8443}${location.pathname}`;
    }

    if (!hasLiveMediaApi && meta) {
      meta.textContent = "Live video requires HTTPS on LAN · Tap Open Camera to launch HTTPS live feed";
    }

    function renderedFrameRect(srcW, srcH, viewW, viewH) {
      if (!srcW || !srcH || !viewW || !viewH) {
        return { x: 0, y: 0, w: viewW || 640, h: viewH || 480 };
      }
      const scale = Math.min(viewW / srcW, viewH / srcH);
      const w = srcW * scale;
      const h = srcH * scale;
      return { x: (viewW - w) / 2, y: (viewH - h) / 2, w, h };
    }

    function clearOverlay() {
      lastBoxes = [];
      if (!overlayCanvas) return;
      const ctx = overlayCanvas.getContext("2d");
      ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }

    function drawDetections(boxes, srcW, srcH) {
      lastBoxes = boxes || [];
      lastSrcSize = [srcW || 640, srcH || 480];
      if (!overlayCanvas || !viewport) return;

      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const vw = viewport.clientWidth || 640;
      const vh = viewport.clientHeight || 260;
      overlayCanvas.width = Math.round(vw * dpr);
      overlayCanvas.height = Math.round(vh * dpr);

      const ctx = overlayCanvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, vw, vh);
      if (!lastBoxes.length) return;

      const rect = renderedFrameRect(lastSrcSize[0], lastSrcSize[1], vw, vh);
      const colorForLabel = {
        sealed: "#22C55E",
        loose: "#F59E0B",
        unsealed: "#EF4444",
      };
      const shortText = {
        sealed: "SEALED",
        loose: "LOOSE",
        unsealed: "NO CAP",
      };

      for (const b of lastBoxes) {
        const bx = rect.x + b.x1 * rect.w;
        const by = rect.y + b.y1 * rect.h;
        const bw = Math.max(8, (b.x2 - b.x1) * rect.w);
        const bh = Math.max(8, (b.y2 - b.y1) * rect.h);
        const col = colorForLabel[b.label] || "#E86F3A";
        const tag = `${shortText[b.label] || b.title || b.cls} ${Math.round((b.conf || 0) * 100)}%`;

        ctx.strokeStyle = col;
        ctx.lineWidth = 2.5;
        ctx.strokeRect(bx, by, bw, bh);

        ctx.font = '700 11px "IBM Plex Mono", "JetBrains Mono", monospace';
        const tw = ctx.measureText(tag).width + 10;
        const ty = Math.max(2, by - 20);
        ctx.fillStyle = col;
        ctx.fillRect(bx, ty, tw, 18);
        ctx.fillStyle = "#111418";
        ctx.textBaseline = "middle";
        ctx.fillText(tag, bx + 5, ty + 9);
      }
    }

    function computeRoiNorm(srcW, srcH) {
      if (!viewport || !reticle) return null;
      const vRect = viewport.getBoundingClientRect();
      const rRect = reticle.getBoundingClientRect();
      const imgRect = renderedFrameRect(srcW, srcH, vRect.width, vRect.height);
      const rx = (rRect.left - vRect.left - imgRect.x) / imgRect.w;
      const ry = (rRect.top - vRect.top - imgRect.y) / imgRect.h;
      const rw = rRect.width / imgRect.w;
      const rh = rRect.height / imgRect.h;
      return {
        x: Math.max(0, Math.min(0.95, rx)),
        y: Math.max(0, Math.min(0.95, ry)),
        w: Math.max(0.1, Math.min(1, rw)),
        h: Math.max(0.1, Math.min(1, rh)),
      };
    }

    function captureActiveFrame() {
      if (frozen && snapCanvas && snapCanvas.width > 0 && snapCanvas.height > 0) {
        return {
          dataUrl: snapCanvas.toDataURL("image/jpeg", 0.9),
          w: snapCanvas.width,
          h: snapCanvas.height,
        };
      }
      if (stream && video.videoWidth > 0 && video.videoHeight > 0) {
        const maxW = 960;
        const scale = video.videoWidth > maxW ? (maxW / video.videoWidth) : 1;
        captureCanvas.width = Math.round(video.videoWidth * scale);
        captureCanvas.height = Math.round(video.videoHeight * scale);
        captureCanvas.getContext("2d").drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
        return {
          dataUrl: captureCanvas.toDataURL("image/jpeg", 0.88),
          w: captureCanvas.width,
          h: captureCanvas.height,
        };
      }
      return null;
    }

    async function runCameraInspection({ record = true } = {}) {
      if (inspecting) return;
      const frame = captureActiveFrame();
      if (!frame) {
        if (record) {
          $("sourceHint").textContent = "Open Camera first to run optical test";
          btnToggle.focus();
        }
        return;
      }

      inspecting = true;
      if (record && btnRunTest) {
        btnRunTest.disabled = true;
        btnRunTest.textContent = "Analyzing…";
      }
      if (badge && record) {
        badge.textContent = frozen ? "OPTICAL CAM · ANALYZING FROZEN" : "OPTICAL CAM · ANALYZING LIVE";
      }

      try {
        const roi = computeRoiNorm(frame.w, frame.h);
        const shouldAutoRecord = !record && autoEnabled && stableLabel && stableFrames >= 1
          && (stableLabel !== lastAutoLoggedLabel || (performance.now() - lastAutoLoggedAt) > 5000);
        const res = await fetch("/api/camera/inspect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: frame.dataUrl, roi, record: record || shouldAutoRecord }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          if (record) {
            $("sourceHint").textContent = data.error || "Camera inspection failed";
          }
          clearOverlay();
          return;
        }
        drawDetections(data.boxes || [], frame.w, frame.h);
        if (data.detected) {
          if (data.label === stableLabel) {
            stableFrames += 1;
          } else {
            stableLabel = data.label;
            stableFrames = 1;
          }
          if (record || shouldAutoRecord) {
            lastAutoLoggedLabel = data.label;
            lastAutoLoggedAt = performance.now();
          }
        } else {
          stableLabel = "";
          stableFrames = 0;
        }
        if (badge) {
          const base = frozen ? "FROZEN" : (autoEnabled ? "AUTO" : "LIVE");
          badge.textContent = data.detected
            ? `OPTICAL CAM · ${base} · ${data.title} (${Math.round((data.confidence || 0) * 100)}%)`
            : `OPTICAL CAM · ${base} · NO CAP IN ROI`;
        }
        if (data.detected) {
          $("sourceHint").textContent = `${data.title} (${Math.round((data.confidence || 0) * 100)}%) · Optical Camera`;
        } else if (record) {
          $("sourceHint").textContent = "No bottle cap detected in ROI";
        }
      } catch (err) {
        if (record) {
          $("sourceHint").textContent = `Camera error: ${err.message || err}`;
        }
      } finally {
        inspecting = false;
        if (record && btnRunTest) {
          btnRunTest.disabled = false;
          btnRunTest.innerHTML = '<svg width="11" height="11" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M4 2.5v11l9-5.5-9-5.5Z" /></svg> Run Test';
        }
      }
    }

    function setAutoMode(enabled) {
      autoEnabled = Boolean(enabled && stream && !frozen);
      if (autoTimer) {
        clearInterval(autoTimer);
        autoTimer = null;
      }
      if (btnAuto) {
        btnAuto.textContent = autoEnabled ? "Live Auto: On" : "Live Auto: Off";
        btnAuto.classList.toggle("primary", autoEnabled);
      }
      if (autoEnabled) {
        autoTimer = setInterval(() => {
          if (stream && !frozen && !inspecting && currentStatus !== "scanning") {
            runCameraInspection({ record: false });
          }
        }, 450);
      }
    }

    function stopCamera() {
      setAutoMode(false);
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
        stream = null;
      }
      frozen = false;
      video.srcObject = null;
      video.classList.remove("active");
      if (snapCanvas) {
        snapCanvas.classList.remove("active");
        snapCanvas.width = 0;
        snapCanvas.height = 0;
      }
      clearOverlay();
      stableLabel = "";
      stableFrames = 0;
      btnToggle.textContent = "Open Camera";
      if (btnSnap) {
        btnSnap.disabled = true;
        btnSnap.textContent = "Freeze Frame";
      }
      if (btnAuto) btnAuto.disabled = true;
      if (recDot) recDot.classList.remove("active");
      if (badge) badge.textContent = "OPTICAL CAM · STANDBY";
      if (fallback) fallback.style.display = "flex";
    }

    btnToggle.addEventListener("click", async () => {
      if (stream) {
        stopCamera();
        return;
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        const httpsUrl = getHttpsTargetUrl();
        if (location.protocol !== "https:" && httpsPort) {
          window.location.href = httpsUrl;
        } else if (meta) {
          meta.textContent = `Camera API unavailable — open ${httpsUrl}`;
        }
        return;
      }
      try {
        if (meta) meta.textContent = "Opening live video feed…";
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        video.srcObject = stream;
        await video.play();
        if (video.videoWidth === 0) {
          await new Promise((resolve) => {
            video.onloadedmetadata = () => resolve();
            setTimeout(resolve, 1000);
          });
        }
        frozen = false;
        clearOverlay();
        video.classList.add("active");
        if (snapCanvas) snapCanvas.classList.remove("active");
        if (fallback) fallback.style.display = "none";
        if (recDot) recDot.classList.add("active");
        if (badge) badge.textContent = "OPTICAL CAM · LIVE VIDEO SCAN";
        btnToggle.textContent = "Close Camera";
        if (btnSnap) {
          btnSnap.disabled = false;
          btnSnap.textContent = "Freeze Frame";
        }
        if (btnAuto) btnAuto.disabled = false;
        $("sourceHint").textContent = "Live video scanning active";
        setAutoMode(true);
        runCameraInspection({ record: false });
      } catch (err) {
        if (meta) meta.textContent = `Camera blocked (${err.name || "permission denied"})`;
        stopCamera();
      }
    });

    if (btnSnap && snapCanvas) {
      btnSnap.addEventListener("click", () => {
        if (!stream) return;
        frozen = !frozen;
        if (frozen) {
          setAutoMode(false);
          const w = video.videoWidth || 640;
          const h = video.videoHeight || 480;
          snapCanvas.width = w;
          snapCanvas.height = h;
          snapCanvas.getContext("2d").drawImage(video, 0, 0, w, h);
          video.classList.remove("active");
          snapCanvas.classList.add("active");
          clearOverlay();
          btnSnap.textContent = "Resume Live";
          if (badge) badge.textContent = "OPTICAL CAM · FROZEN (CLICK RUN TEST)";
        } else {
          snapCanvas.classList.remove("active");
          video.classList.add("active");
          clearOverlay();
          btnSnap.textContent = "Freeze Frame";
          if (badge) badge.textContent = "OPTICAL CAM · LIVE VIDEO SCAN";
          setAutoMode(true);
          runCameraInspection({ record: false });
        }
      });
    }

    if (btnAuto) {
      btnAuto.addEventListener("click", () => {
        if (!stream || frozen) return;
        setAutoMode(!autoEnabled);
      });
    }

    if (btnRunTest) {
      btnRunTest.addEventListener("click", () => {
        runCameraInspection({ record: true });
      });
    }

    window.addEventListener("resize", () => {
      if (lastBoxes.length) drawDetections(lastBoxes, lastSrcSize[0], lastSrcSize[1]);
    });
  }

  window.addEventListener("resize", () => renderGraphsOnce(performance.now()));

  initCameraControls();
  resetGraphsToStillBaseline();
  connectWs();
  renderGraphsOnce(performance.now());
})();
