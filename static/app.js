(() => {
  const LABELS = ["harassment", "hate_speech_slurs", "spam", "severe_toxicity"];
  const LABEL_COLORS = {
    harassment: "#f59e0b",
    hate_speech_slurs: "#ef4444",
    spam: "#a855f7",
    severe_toxicity: "#ec4899",
  };
  const relativeTimeFormatter = new Intl.RelativeTimeFormat(navigator.language || "en", {
    numeric: "auto",
  });

  let ws = null;
  let feedItems = [];
  let currentFilter = "ALL";
  let selectedEventId = null;
  let simRunning = false;
  let latestMetrics = null;
  let latestEval = null;

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  // Tab navigation
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "eval" && !latestEval) {
        fetchEvaluation();
      }
    });
  });

  // Feed filters
  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentFilter = btn.dataset.filter;
      renderFeed();
    });
  });

  // Rate slider readout
  $("sim-rate").addEventListener("input", (e) => {
    $("sim-rate-val").textContent = parseFloat(e.target.value).toFixed(1);
  });

  // Simulator start/stop
  $("btn-sim-toggle").addEventListener("click", () => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (simRunning) {
      ws.send(JSON.stringify({ type: "simulator_stop" }));
    } else {
      ws.send(
        JSON.stringify({
          type: "simulator_start",
          scenario: $("sim-scenario").value,
          rate_hz: parseFloat($("sim-rate").value),
        })
      );
    }
  });

  // Manual chat submission
  $("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = $("chat-input").value.trim();
    const username = $("chat-user").value.trim() || "live_tester";
    if (!text) return;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "chat", username, channel: "#live-main", text }));
    } else {
      fetch("/api/v1/moderate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, text }),
      }).then((r) => r.json()).then((evt) => {
        pushFeedEvent(evt);
      });
    }
    $("chat-input").value = "";
  });

  // Preset buttons
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("chat-input").value = btn.dataset.preset;
      $("chat-form").dispatchEvent(new Event("submit"));
    });
  });

  // Flood test x5
  $("btn-flood-test").addEventListener("click", () => {
    const botUser = "raid_bot_" + Math.floor(10 + Math.random() * 89);
    const spamText = "CLAIM FREE CRYPTO AIRDROP NOW!! http://fast-drop.xyz";
    for (let i = 0; i < 5; i++) {
      setTimeout(() => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "chat", username: botUser, channel: "#live-main", text: spamText }));
        }
      }, i * 120);
    }
  });

  $("btn-refresh-audit").addEventListener("click", fetchAuditQueue);
  $("btn-save-policy").addEventListener("click", savePolicyThresholds);

  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws/stream`);

    ws.onopen = () => {
      $("ws-status").className = "ws-pill online";
      $("ws-status-text").textContent = "LIVE WS CONNECTED";
    };

    ws.onclose = () => {
      $("ws-status").className = "ws-pill offline";
      $("ws-status-text").textContent = "RECONNECTING...";
      setTimeout(connectWebSocket, 1800);
    };

    ws.onmessage = (msg) => {
      const data = JSON.parse(msg.data);
      if (data.type === "snapshot") {
        latestMetrics = data.metrics;
        latestEval = data.evaluation;
        if (data.metrics && data.metrics.recent_events) {
          feedItems = [...data.metrics.recent_events].reverse();
        }
        updateSimulatorUI(data.simulator);
        renderKPIs();
        renderFeed();
        renderSparkline();
        renderEvaluation();
        renderPolicySliders(data.metrics.policy);
        fetchAuditQueue();
      } else if (data.type === "moderation_event") {
        latestMetrics = data.metrics;
        if (data.simulator) updateSimulatorUI(data.simulator);
        pushFeedEvent(data.event);
        renderKPIs();
        renderSparkline();
        if (data.event.action !== "ALLOW") {
          fetchAuditQueue();
        }
      } else if (data.type === "simulator_status") {
        updateSimulatorUI(data.simulator);
      } else if (data.type === "policy_updated") {
        renderPolicySliders(data.policy);
      } else if (data.type === "review_updated") {
        fetchAuditQueue();
      }
    };
  }

  function updateSimulatorUI(sim) {
    if (!sim) return;
    simRunning = !!sim.running;
    const btn = $("btn-sim-toggle");
    if (simRunning) {
      btn.textContent = "Stop Live Stream";
      btn.className = "btn btn-danger";
    } else {
      btn.textContent = "Start Live Stream";
      btn.className = "btn btn-primary";
    }
  }

  function pushFeedEvent(evt) {
    feedItems.unshift(evt);
    if (feedItems.length > 80) feedItems.pop();
    if (!selectedEventId || evt.action !== "ALLOW") {
      selectedEventId = evt.event_id;
      renderInspector(evt);
    }
    renderFeed();
  }

  function renderKPIs() {
    if (!latestMetrics) return;
    const m = latestMetrics;
    $("kpi-total").textContent = m.total_processed.toLocaleString();
    $("kpi-sub-actions").textContent = `${m.action_counts.AUTO_BLOCK} blocked · ${m.action_counts.FLAG_REVIEW} flagged`;
    $("kpi-flag-rate").textContent = (m.flagged_rate * 100).toFixed(1) + "%";
    $("kpi-sub-labels").textContent = `H:${m.label_counts.harassment} · Slur:${m.label_counts.hate_speech_slurs} · Spam:${m.label_counts.spam}`;
    $("kpi-latency").textContent = `${m.latency_ms.p50.toFixed(2)} / ${m.latency_ms.p95.toFixed(2)} ms`;
    $("kpi-sub-p99").textContent = `P99: ${m.latency_ms.p99.toFixed(2)} ms (CPU real-time)`;
    $("kpi-floods").textContent = `${m.flood_events} floods`;
    $("kpi-sub-users").textContent = `${m.active_stream_users} active chatters (60s window)`;
    $("header-throughput").textContent = m.throughput_msg_per_sec.toFixed(1);
  }

  function renderFeed() {
    const container = $("chat-feed");
    const filtered = feedItems.filter((item) => {
      if (currentFilter === "FLAGGED") return item.action !== "ALLOW";
      if (currentFilter === "ALLOW") return item.action === "ALLOW";
      return true;
    });

    if (filtered.length === 0) {
      container.innerHTML = `<div class="empty-state">No messages match the selected filter yet.</div>`;
      return;
    }

    container.innerHTML = filtered
      .map((item) => {
        const labelsHtml = item.triggered_labels
          .map((l) => `<span class="badge-label">${escapeHtml(l)}</span>`)
          .join(" ");
        const floodBadge = item.flood_detected ? `<span class="badge-flood">FLOOD BURST x${item.burst_count}</span>` : "";
        const normChanged = item.normalized_text && item.normalized_text !== item.raw_text.toLowerCase();
        const normHtml = normChanged
          ? `<div class="feed-norm">normalized &rarr; ${escapeHtml(item.normalized_text)}</div>`
          : "";
        const selClass = item.event_id === selectedEventId ? "selected" : "";
        const publishedAt = publicationTimeMarkup(item.timestamp);

        return `
          <div class="feed-item action-${item.action} ${selClass}" data-id="${item.event_id}">
            <div class="feed-meta">
              <div>
                <span class="user-tag">@${escapeHtml(item.username)}</span>
                ${publishedAt}
                <span class="badge-action badge-${item.action}">${item.action}</span>
                ${labelsHtml}
                ${floodBadge}
              </div>
              <span class="mono-badge">${item.latency_ms.toFixed(2)} ms</span>
            </div>
            <div class="feed-text">${escapeHtml(item.raw_text)}</div>
            ${normHtml}
          </div>
        `;
      })
      .join("");

    container.querySelectorAll(".feed-item").forEach((el) => {
      el.addEventListener("click", () => {
        selectedEventId = el.dataset.id;
        const found = feedItems.find((x) => x.event_id === selectedEventId);
        if (found) renderInspector(found);
        renderFeed();
      });
    });
  }

  function formatRelativeTime(timestampMs) {
    const elapsedSeconds = Math.max(0, Math.floor((Date.now() - timestampMs) / 1000));
    if (elapsedSeconds < 5) return relativeTimeFormatter.format(0, "second");
    if (elapsedSeconds < 60) return relativeTimeFormatter.format(-elapsedSeconds, "second");

    const elapsedMinutes = Math.floor(elapsedSeconds / 60);
    if (elapsedMinutes < 60) return relativeTimeFormatter.format(-elapsedMinutes, "minute");

    const elapsedHours = Math.floor(elapsedMinutes / 60);
    if (elapsedHours < 24) return relativeTimeFormatter.format(-elapsedHours, "hour");

    const elapsedDays = Math.floor(elapsedHours / 24);
    if (elapsedDays < 30) return relativeTimeFormatter.format(-elapsedDays, "day");

    const elapsedMonths = Math.floor(elapsedDays / 30.4375);
    if (elapsedMonths < 12) return relativeTimeFormatter.format(-elapsedMonths, "month");
    return relativeTimeFormatter.format(-Math.floor(elapsedDays / 365.25), "year");
  }

  function publicationTimeMarkup(timestamp) {
    if (timestamp === null || timestamp === undefined || timestamp === "") return "";
    const timestampMs = Number(timestamp) * 1000;
    const date = new Date(timestampMs);
    if (!Number.isFinite(timestampMs) || Number.isNaN(date.getTime())) return "";

    return `<time class="publication-time" datetime="${date.toISOString()}" data-timestamp="${timestampMs}" title="${escapeHtml(date.toLocaleString())}">${escapeHtml(formatRelativeTime(timestampMs))}</time>`;
  }

  function refreshPublicationTimes() {
    document.querySelectorAll(".publication-time[data-timestamp]").forEach((time) => {
      time.textContent = formatRelativeTime(Number(time.dataset.timestamp));
    });
  }

  function renderInspector(evt) {
    $("inspector-latency").textContent = `${evt.latency_ms.toFixed(2)} ms`;
    const probsHtml = LABELS.map((lbl) => {
      const p = evt.probabilities[lbl] || 0;
      const pct = Math.round(p * 100);
      return `
        <div class="prob-row">
          <div class="prob-head">
            <span>${lbl}</span>
            <span>${pct}%</span>
          </div>
          <div class="prob-track">
            <div class="prob-fill" style="width:${pct}%; background:${LABEL_COLORS[lbl]}"></div>
          </div>
        </div>
      `;
    }).join("");

    const sig = evt.signals || {};
    const signalHtml = `
      <span class="signal-pill">obfuscation: ${((sig.obfuscation_score || 0) * 100).toFixed(0)}%</span>
      <span class="signal-pill">caps: ${((sig.caps_ratio || 0) * 100).toFixed(0)}%</span>
      <span class="signal-pill">urls: ${sig.url_count || 0}</span>
      <span class="signal-pill">mentions: ${sig.mention_count || 0}</span>
      ${sig.had_invisible_chars ? `<span class="signal-pill">zero-width stripped</span>` : ""}
      ${sig.had_spaced_obfuscation ? `<span class="signal-pill">spaced-text collapsed</span>` : ""}
    `;

    // Pick top label by probability for attribution display
    const topLabel = LABELS.reduce((best, cur) =>
      (evt.probabilities[cur] || 0) > (evt.probabilities[best] || 0) ? cur : best, LABELS[0]
    );
    const attrs = (evt.attributions && evt.attributions[topLabel]) || [];
    const attrHtml = attrs.length
      ? attrs
          .map((a) => {
            const cls = a.contribution >= 0 ? "attr-pos" : "attr-neg";
            const sign = a.contribution >= 0 ? "+" : "";
            return `<span class="attr-chip ${cls}">${escapeHtml(a.kind)}:${escapeHtml(a.feature)} (${sign}${a.contribution.toFixed(2)})</span>`;
          })
          .join("")
      : `<span class="muted-note">No strong risk tokens triggered above threshold.</span>`;

    $("xai-inspector").innerHTML = `
      <div><strong>@${escapeHtml(evt.username)}</strong> &middot; <span class="badge-action badge-${evt.action}">${evt.action}</span></div>
      <div class="muted-note" style="margin: 0.35rem 0 0.7rem;">"${escapeHtml(evt.raw_text)}"</div>
      ${probsHtml}
      <div class="xai-section-title">Stream &amp; Adversarial Signals</div>
      <div class="signal-pills">${signalHtml}</div>
      <div class="xai-section-title">Top Feature Attributions (${topLabel})</div>
      <div class="attr-list">${attrHtml}</div>
    `;
  }

  function renderSparkline() {
    const svg = $("risk-sparkline");
    const pts = feedItems.slice(0, 40).reverse();
    if (pts.length === 0) {
      svg.innerHTML = "";
      return;
    }
    const w = 400;
    const h = 54;
    const step = w / Math.max(pts.length - 1, 1);
    const pathD = pts
      .map((item, idx) => {
        const x = idx * step;
        const y = h - 6 - item.max_score * (h - 14);
        return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

    const circles = pts
      .map((item, idx) => {
        const x = idx * step;
        const y = h - 6 - item.max_score * (h - 14);
        const col =
          item.action === "AUTO_BLOCK" ? "#ef4444" : item.action === "FLAG_REVIEW" ? "#f59e0b" : "#10b981";
        return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.8" fill="${col}" />`;
      })
      .join("");

    svg.innerHTML = `
      <line x1="0" y1="27" x2="400" y2="27" stroke="#243047" stroke-dasharray="3 3" />
      <path d="${pathD}" fill="none" stroke="#38bdf8" stroke-width="1.8" />
      ${circles}
    `;
  }

  async function fetchAuditQueue() {
    const res = await fetch("/api/v1/audit?limit=15");
    const data = await res.json();
    const list = $("review-queue");
    if (!data.events || data.events.length === 0) {
      list.innerHTML = `<div class="empty-state">No flagged or blocked messages logged yet.</div>`;
      return;
    }
    list.innerHTML = data.events
      .map((ev) => {
        const statusText =
          ev.human_status === "PENDING"
            ? `<div class="review-actions">
                 <button class="btn-confirm" data-rev="${ev.event_id}" data-dec="CONFIRMED_VIOLATION">Confirm Violation</button>
                 <button class="btn-fp" data-rev="${ev.event_id}" data-dec="FALSE_POSITIVE">False Positive</button>
               </div>`
            : `<div class="muted-note" style="margin-top:0.3rem;">Reviewed: <strong>${ev.human_status}</strong></div>`;
        return `
          <div class="review-item">
            <div style="display:flex;justify-content:space-between;">
              <strong>@${escapeHtml(ev.username)}</strong>
              <span style="display:flex;align-items:center;gap:0.5rem;">
                ${publicationTimeMarkup(ev.timestamp)}
                <span class="badge-action badge-${ev.action}">${ev.action}</span>
              </span>
            </div>
            <div style="margin-top:0.25rem;">${escapeHtml(ev.raw_text)}</div>
            ${statusText}
          </div>
        `;
      })
      .join("");

    list.querySelectorAll("[data-rev]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/api/v1/audit/${btn.dataset.rev}/review`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ decision: btn.dataset.dec }),
        });
        fetchAuditQueue();
      });
    });
  }

  async function fetchEvaluation() {
    const res = await fetch("/api/v1/evaluation");
    latestEval = await res.json();
    renderEvaluation();
  }

  function renderEvaluation() {
    if (!latestEval || !latestEval.test_metrics) return;
    const tm = latestEval.test_metrics;
    const lat = latestEval.latency_benchmark;
    const rob = latestEval.robustness;

    $("eval-summary-kpis").innerHTML = `
      <div class="mini-stat"><div class="label">Micro F1</div><div class="val">${(tm.micro_f1 * 100).toFixed(1)}%</div></div>
      <div class="mini-stat"><div class="label">Macro F1</div><div class="val">${(tm.macro_f1 * 100).toFixed(1)}%</div></div>
      <div class="mini-stat"><div class="label">Exact Match</div><div class="val">${(tm.subset_exact_match * 100).toFixed(1)}%</div></div>
      <div class="mini-stat"><div class="label">Hamming Loss</div><div class="val">${tm.hamming_loss.toFixed(4)}</div></div>
    `;

    const rows = Object.entries(tm.per_label)
      .map(([lbl, st]) => {
        return `
          <tr>
            <td><code>${lbl}</code></td>
            <td>${(st.precision * 100).toFixed(1)}%</td>
            <td>${(st.recall * 100).toFixed(1)}%</td>
            <td><strong>${(st.f1 * 100).toFixed(1)}%</strong></td>
            <td>${st.roc_auc.toFixed(4)}</td>
            <td>${st.support_positive}</td>
          </tr>
        `;
      })
      .join("");

    $("eval-label-table").innerHTML = `
      <table>
        <thead><tr><th>Label</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>Support</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    `;

    $("eval-robustness").innerHTML = `
      <div class="eval-kpis" style="grid-template-columns:repeat(2,1fr);">
        <div class="mini-stat"><div class="label">P50 Latency (CPU)</div><div class="val">${lat.p50_ms} ms</div></div>
        <div class="mini-stat"><div class="label">Throughput</div><div class="val">${lat.throughput_msg_per_sec} msg/s</div></div>
        <div class="mini-stat"><div class="label">Hard-Negative Pass</div><div class="val">${(rob.hard_negative_pass_rate * 100).toFixed(0)}%</div></div>
        <div class="mini-stat"><div class="label">Evasion Catch Rate</div><div class="val">${(rob.adversarial_catch_rate * 100).toFixed(0)}%</div></div>
      </div>
      <p class="muted-note">
        Trained on ${latestEval.dataset.train_count} messages (${latestEval.dataset.feature_dimensions.toLocaleString()} sparse features)
        and evaluated on ${latestEval.dataset.test_count} strictly disjoint test utterances including gaming slang traps and leetspeak/zero-width evasions.
      </p>
    `;
  }

  function renderPolicySliders(policy) {
    if (!policy) return;
    $("policy-sliders").innerHTML = LABELS.map((lbl) => {
      const fVal = policy.flag_thresholds[lbl];
      const bVal = policy.block_thresholds[lbl];
      return `
        <div class="slider-box">
          <h4>${lbl}</h4>
          <div class="slider-row">
            <span>Flag Review</span>
            <input type="range" min="0.15" max="0.85" step="0.05" value="${fVal}" data-kind="flag" data-label="${lbl}" />
            <code id="val-flag-${lbl}">${fVal.toFixed(2)}</code>
          </div>
          <div class="slider-row">
            <span>Auto-Block</span>
            <input type="range" min="0.30" max="0.95" step="0.05" value="${bVal}" data-kind="block" data-label="${lbl}" />
            <code id="val-block-${lbl}">${bVal.toFixed(2)}</code>
          </div>
        </div>
      `;
    }).join("");

    $("policy-sliders").querySelectorAll("input[type=range]").forEach((inp) => {
      inp.addEventListener("input", () => {
        $(`val-${inp.dataset.kind}-${inp.dataset.label}`).textContent = parseFloat(inp.value).toFixed(2);
      });
    });
  }

  async function savePolicyThresholds() {
    const flag_thresholds = {};
    const block_thresholds = {};
    $("policy-sliders").querySelectorAll("input[type=range]").forEach((inp) => {
      const v = parseFloat(inp.value);
      if (inp.dataset.kind === "flag") flag_thresholds[inp.dataset.label] = v;
      else block_thresholds[inp.dataset.label] = v;
    });
    await fetch("/api/v1/policy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ flag_thresholds, block_thresholds }),
    });
    const btn = $("btn-save-policy");
    const prev = btn.textContent;
    btn.textContent = "Applied Live!";
    setTimeout(() => (btn.textContent = prev), 1500);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  setInterval(refreshPublicationTimes, 30000);
  connectWebSocket();
})();
