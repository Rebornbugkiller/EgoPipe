"use strict";
const $ = (id) => document.getElementById(id);
const labels = {
  pass: "通过",
  exclude: "已排除",
  review: "待处理",
  error: "检查失败",
};
const routes = { caption: "动作描述", handpose: "手部标注" };
const icons = {
  pass: "check",
  exclude: "cross",
  review: "review",
  error: "alert",
};
const reasons = {
  calibrated_rules_passed: "已满足当前规则",
  manual_review: "已有人工复核结论",
  ai_review: "已有 AI 质检结论",
  exact_duplicate: "完全重复的视频",
  invalid_media: "视频文件损坏或无有效视频流",
  check_failed: "检查未完成",
  rules_uncalibrated: "规则尚未校准，暂不打标",
  hand_detector_unavailable: "未配置手部检测器",
  hand_detector_failed: "手部检测执行失败",
  incomplete_decode: "全片解码未完成",
  incomplete_sampling: "抽样没有完成",
  route_rules_missing: "当前用途尚未设置规则",
  source_unreadable: "源文件无法读取",
  hand_model_missing_or_unreadable: "手部模型缺失或不可读取",
  source_changed_during_check: "检查期间源文件发生变化",
  source_changed_during_hash: "计算指纹期间源文件发生变化",
  nonmonotonic_timestamps: "视频时间戳不连续",
  unsupported_display_matrix: "显示方向待处理",
  unsupported_color_format: "色彩格式待处理",
  analysis_cache_or_worker_failed: "检测进程或缓存读取失败",
  worker_timeout: "检测超时",
  unsupported_hdr: "HDR 画面待处理",
  no_video_stream: "没有视频轨",
  empty_file: "空文件",
  decode_error: "视频解码失败",
  source_hash_timeout: "计算文件指纹超时",
};
const metrics = {
  black_ratio: ["黑屏比例", "ratio", true],
  overexposed_ratio: ["过曝比例", "ratio", true],
  blur_ratio: ["模糊比例", "ratio", true],
  low_information_ratio: ["低信息画面", "ratio", true],
  blockiness_mean: ["块状失真候选", "number", true],
  border_ratio_mean: ["黑边占比", "ratio", true],
  hand_visible_ratio: ["手部可见率", "ratio", false],
  hand_usable_ratio: ["手部可用率", "ratio", false],
  single_hand_ratio: ["单手画面", "ratio", false],
  two_hands_ratio: ["双手画面", "ratio", false],
  hand_small_ratio: ["手部过小", "ratio", true],
  hand_edge_ratio: ["手部触边", "ratio", true],
  hand_blur_ratio: ["手部模糊", "ratio", true],
  hand_dark_ratio: ["手部过暗", "ratio", true],
  hand_overexposed_ratio: ["手部过曝", "ratio", true],
  freeze_ratio: ["冻结候选", "ratio", true],
  static_ratio: ["低运动比例", "ratio", false],
  operation_active_ratio: ["操作活跃候选", "ratio", false],
  tracking_failure_ratio: ["背景跟踪失败", "ratio", true],
  shake_ratio: ["抖动候选", "ratio", true],
  scene_change_ratio: ["画面跳变候选", "ratio", true],
  duration_s: ["视频时长", "seconds", false],
  fps: ["平均帧率", "number", false],
  width: ["画面宽度", "number", false],
  height: ["画面高度", "number", false],
};
const groups = {
  quality: [
    "black_ratio",
    "overexposed_ratio",
    "blur_ratio",
    "low_information_ratio",
    "blockiness_mean",
    "border_ratio_mean",
  ],
  hands: [
    "hand_visible_ratio",
    "hand_usable_ratio",
    "single_hand_ratio",
    "two_hands_ratio",
    "hand_small_ratio",
    "hand_edge_ratio",
    "hand_blur_ratio",
    "hand_dark_ratio",
    "hand_overexposed_ratio",
  ],
  motion: [
    "freeze_ratio",
    "static_ratio",
    "operation_active_ratio",
    "tracking_failure_ratio",
    "shake_ratio",
    "scene_change_ratio",
  ],
};
const state = {
  batch: null,
  route: new URLSearchParams(location.search).get("route") === "handpose" ? "handpose" : "caption",
  status: "all",
  diagnostic: "all",
  query: "",
  sort: "pending",
  page: 0,
  pageSize: 16,
  selected: null,
  detail: null,
  metricGroup: "quality",
  view: "video",
  evidence: 0,
  drafts: new Map(),
  request: 0,
  saving: false,
  toastTimer: null,
};
function workbenchDefaultModule() {
  const value = document.body.dataset.defaultModule;
  return ["precheck", "hand-qc", "caption"].includes(value) ? value : "precheck";
}
let handBatchContext = null;
function renderBatchContext() {
  if (location.hash === "#hand-qc") {
    $("batch-name").textContent = "手部标注";
    $("batch-name").title = handBatchContext?.run || "手部标注可视化与质检";
    $("batch-date").textContent = handBatchContext ? `${handBatchContext.sources} 段视频` : "在右侧选择标注批次";
    $("rule-version").textContent = handBatchContext ? `批次 · ${handBatchContext.run}` : "源视频与标注只读";
  } else if (state.batch) {
    const b = state.batch;
    $("batch-name").textContent = b.name;
    $("batch-name").title = b.name;
    $("batch-date").textContent = b.rows.length
      ? date(b.rows.reduce((latest, r) => Math.max(latest, r.created_at), 0)) : "空批次";
    $("rule-version").textContent = `规则 · ${b.rules_revision}`;
  }
}
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (x) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        x
      ],
  );
const icon = (name) => `<svg aria-hidden="true"><use href="#i-${name}"/></svg>`;
const finite = (v) => typeof v === "number" && Number.isFinite(v);
const time = (value, decimal = false) => {
  if (!finite(value)) return "—";
  const s = Math.max(0, value),
    h = Math.floor(s / 3600),
    m = Math.floor((s % 3600) / 60);
  return (
    (h ? `${h}:` : "") +
    String(m).padStart(2, "0") +
    ":" +
    (decimal
      ? (s % 60).toFixed(1).padStart(4, "0")
      : String(Math.floor(s % 60)).padStart(2, "0"))
  );
};
const percent = (v) =>
  finite(v)
    ? `${(v * 100).toFixed(Number.isInteger(v * 100) ? 0 : 1)}%`
    : "未测";
const date = (value) =>
  finite(value)
    ? new Date(value * 1000).toLocaleString("zh-CN", { hour12: false })
    : "—";
const badge = (status, prefix = "", label = labels[status] || status) =>
  `<span class="badge ${esc(status)}">${esc(prefix)}${esc(label)}</span>`;
const reviewLabel = (review) => review?.review_kind === "ai" ? "AI 质检" : "人工复核";
const outcomeLabel = (outcome) => {
  const label = labels[outcome.decision] || outcome.decision;
  if (outcome.review?.review_kind !== "ai") return label;
  if (outcome.review.decision === "review" && outcome.decision !== "review") return label;
  return `AI 质检${label}`;
};
const outcomeBadge = (outcome, prefix = "") => badge(outcome.decision, prefix, outcomeLabel(outcome));
function workflowStatus(record, route = state.route, batch = state.batch) {
  const supplied = record.workflow?.[route]?.annotation_eligible;
  const eligible = typeof supplied === "boolean" ? supplied
    : batch.mode === "enforce" && record.routes[route].decision === "pass";
  return eligible ? "eligible" : "pending";
}
function workflowBadge(record, route = state.route, prefix = "") {
  const eligible = workflowStatus(record, route) === "eligible";
  return badge(eligible ? "pass" : "review", prefix, eligible ? "合格" : "待处理");
}
function exportName(kind, route = state.route, mode = state.batch.mode) {
  if (kind === "pass") kind = mode === "report" ? "candidates" : "accepted";
  return kind.endsWith(".csv") ? kind : `${kind}.${route}.jsonl`;
}
function reason(code) {
  if (reasons[code]) return reasons[code];
  if (code.startsWith("policy:"))
    return `${metrics[code.slice(7)]?.[0] || code.slice(7)}未达到当前规则`;
  if (code.startsWith("metric_unavailable:"))
    return `${metrics[code.slice(19)]?.[0] || code.slice(19)}暂不可测`;
  return code.replaceAll("_", " ");
}
function mediaUrl(kind, id, extra = "") {
  return `/${kind}/${encodeURIComponent(id)}${extra}?snapshot=${encodeURIComponent(state.batch.snapshot)}`;
}
function evidenceUrl(id, index = 0) {
  return mediaUrl("evidence", id, `/${index}`);
}
async function api(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  const data = await response.json();
  if (!response.ok) {
    const e = new Error(data.error || "请求失败，请重试");
    e.status = response.status;
    throw e;
  }
  return data;
}
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    $("toast").hidden = true;
  }, 3500);
}
function filtered() {
  if (!state.batch) return [];
  const priority = { review: 0, error: 1, exclude: 2, pass: 3 };
  return state.batch.rows
    .filter((r) => {
      const outcome = r.routes[state.route];
      if (state.status !== "all" && workflowStatus(r) !== state.status)
        return false;
      if (state.diagnostic !== "all" && outcome.decision !== state.diagnostic)
        return false;
      const text = [
        r.name,
        r.source_id,
        JSON.stringify(r.provenance),
        ...(outcome.reasons || []).map(reason),
      ]
        .join(" ")
        .toLowerCase();
      return !state.query || text.includes(state.query.toLowerCase());
    })
    .sort((a, b) =>
      state.sort === "duration"
        ? (b.duration_s || 0) - (a.duration_s || 0)
        : state.sort === "name"
          ? a.name.localeCompare(b.name, "zh-CN")
          : Number(workflowStatus(a) === "eligible") - Number(workflowStatus(b) === "eligible") ||
            priority[a.routes[state.route].decision] -
              priority[b.routes[state.route].decision] ||
            a.name.localeCompare(b.name, "zh-CN"),
    );
}
function rememberDraft() {
  if (!state.detail || state.saving) return;
  state.drafts.set(`${state.selected}:${state.route}`, {
    reviewer: $("reviewer").value,
    evidence: $("review-reason").value,
    decision:
      document.querySelector("input[name=decision]:checked")?.value ||
      "exclude",
  });
}
function renderOverview() {
  const b = state.batch;
  if (!b) return;
  renderBatchContext();
  $("mode-badge").textContent =
    b.mode === "report" ? "仅报告模式" : "准入清单模式";
  $("mode-note").textContent = b.notice || (
    b.mode === "report"
      ? "仅生成质检报告，不自动送标；包括通过候选在内，全部留在待处理。"
      : "通过清单供自动标注使用；未通过的留在待处理，暂不打标。");
  for (const value of ["all", "eligible", "pending"]) {
    const count =
      value === "all"
        ? b.rows.length
        : b.rows.filter((r) => workflowStatus(r) === value).length;
    $(`count-${value}`).textContent = count;
    const button = document.querySelector(`[data-status="${value}"]`);
    button.classList.toggle("active", state.status === value);
    button.setAttribute("aria-pressed", String(state.status === value));
  }
  const pending = b.rows.filter(
    (r) => workflowStatus(r) === "pending",
  ).length;
  $("nav-review-count").textContent = pending;
  $("nav-review").classList.toggle(
    "active",
    state.status === "pending" && location.hash !== "#hand-qc",
  );
  $("nav-all").classList.toggle(
    "active",
    state.status !== "pending" && location.hash !== "#hand-qc",
  );
  document.querySelectorAll("[data-route]").forEach((button) => {
    const selected = button.dataset.route === state.route;
    button.classList.toggle("active", selected);
    button.setAttribute("aria-pressed", String(selected));
  });
  $("export-kind").options[1].textContent =
    b.mode === "report" ? "当前用途通过候选" : "当前用途通过清单";
  $("pending-note").textContent = b.mode === "report"
    ? "报告模式全部暂不打标" : "自动质检未通过，暂不打标";
}
function renderList() {
  const rows = filtered(),
    pages = Math.max(1, Math.ceil(rows.length / state.pageSize));
  state.page = Math.min(state.page, pages - 1);
  $("filtered-count").textContent = rows.length;
  $("page-label").textContent = `第 ${state.page + 1} / ${pages} 页`;
  $("prev-page").disabled = state.page === 0;
  $("next-page").disabled = state.page >= pages - 1;
  const visible = rows.slice(
    state.page * state.pageSize,
    (state.page + 1) * state.pageSize,
  );
  $("video-list").innerHTML = visible.length
    ? visible
        .map((r) => {
          const outcome = r.routes[state.route];
          const title = r.provenance?.title || r.name;
          const note = r.routes[state.route].reasons?.includes(
            "exact_duplicate",
          )
            ? "重复副本"
            : state.batch.mode === "report" && outcome.decision === "pass"
              ? "质检通过候选，报告模式暂不打标"
            : outcome.decision === "error" || outcome.decision === "exclude"
              ? `诊断：${outcomeLabel(outcome)}`
            : outcome.review
              ? outcome.review.review_kind === "ai" && outcome.review.decision === "review"
                ? "AI 质检待处理" : reviewLabel(outcome.review)
              : `${r.sample_count} 个均匀样本`;
          return `<button class="video-row ${state.selected === r.source_id ? "selected" : ""}" data-id="${esc(r.source_id)}" aria-label="${esc(title)}，${workflowStatus(r) === "eligible" ? "合格" : "待处理"}，${esc(outcomeLabel(outcome))}" aria-pressed="${state.selected === r.source_id}"><span class="thumb">${icon("film")}${r.has_evidence ? `<img src="${evidenceUrl(r.source_id)}" loading="lazy" alt="">` : ""}<span class="thumb-time">${time(r.duration_s)}</span></span><span><div class="row-title" title="${esc(r.name)}">${esc(title)}</div><div class="row-meta"><span>${r.width && r.height ? `${r.width} × ${r.height}` : "无画面信息"}</span>${r.duplicate_count > 1 ? "<span>· 同源副本</span>" : ""}</div><div class="row-bottom">${workflowBadge(r)}<span class="row-note">${esc(note)}</span></div></span></button>`;
        })
        .join("")
    : `<div class="empty-list">${icon("search")}没有符合条件的视频<br><button class="button" id="clear-filter">清除筛选</button></div>`;
  $("clear-filter")?.addEventListener("click", () => {
    state.status = "all";
    state.diagnostic = "all";
    $("diagnostic-kind").value = "all";
    state.query = "";
    $("search").value = "";
    applyFilter();
  });
  $("video-list")
    .querySelectorAll("[data-id]")
    .forEach((button) =>
      button.addEventListener("click", () => selectVideo(button.dataset.id)),
    );
  $("video-list")
    .querySelectorAll("img")
    .forEach((img) =>
      img.addEventListener("error", () => {
        img.hidden = true;
      }),
    );
  updateNavigation();
}
function updateNavigation() {
  const rows = filtered(),
    index = rows.findIndex((r) => r.source_id === state.selected);
  $("previous-video").disabled = index <= 0;
  $("next-video").disabled = index < 0 || index >= rows.length - 1;
}
async function applyFilter() {
  renderOverview();
  renderList();
  const rows = filtered();
  if (!rows.some((r) => r.source_id === state.selected))
    await selectVideo(rows[0]?.source_id || null);
}
async function refresh() {
  const button = $("refresh");
  const previousBatch = state.batch;
  button.disabled = true;
  $("global-error").hidden = true;
  try {
    const batch = await api("/api/batch");
    state.batch = batch;
    if (batch.snapshot === null && !location.hash) location.hash = workbenchDefaultModule();
    renderOverview();
    renderList();
    const rows = filtered(),
      selected = rows.some((r) => r.source_id === state.selected)
        ? state.selected
        : rows[0]?.source_id;
    await selectVideo(selected || null, true);
  } catch (e) {
    $("batch-name").textContent = previousBatch?.snapshot ? "预检更新失败" : "预检加载失败";
    $("batch-name").title = e.message;
    $("global-error").textContent = e.message;
    $("global-error").hidden = false;
  } finally {
    button.disabled = false;
  }
}
async function selectVideo(id, force = false) {
  if (id === state.selected && !force && state.detail) return;
  rememberDraft();
  const request = ++state.request;
  $("player").pause();
  state.selected = id;
  state.detail = null;
  state.evidence = 0;
  renderList();
  $("detail-content").hidden = true;
  $("detail-empty").hidden = false;
  if (!id) {
    $("player").removeAttribute("src");
    $("player").load();
    return;
  }
  document.body.classList.add("loading");
  try {
    const detail = await api(
      `/api/report/${encodeURIComponent(id)}?snapshot=${encodeURIComponent(state.batch.snapshot)}`,
    );
    if (request !== state.request) return;
    state.detail = detail;
    $("detail-empty").hidden = true;
    $("detail-content").hidden = false;
    renderDetail();
  } catch (e) {
    if (request === state.request) {
      $("global-error").textContent = e.message;
      $("global-error").hidden = false;
    }
  } finally {
    if (request === state.request) document.body.classList.remove("loading");
  }
}
function renderDetail() {
  const d = state.detail,
    r = d.report,
    a = r.analysis,
    meta = a.metadata || {};
  const row = state.batch.rows.find((row) => row.source_id === state.selected);
  $("source-id").textContent = r.source.source_id;
  $("video-title").textContent =
    r.source.provenance?.title || row?.name || r.source.video_path;
  $("video-spec").textContent = [
    meta.width && meta.height ? `${meta.width} × ${meta.height}` : null,
    finite(meta.fps) ? `${meta.fps.toFixed(1)} fps` : null,
    time(meta.duration_s),
  ]
    .filter(Boolean)
    .join(" · ");
  if (d.media_state === "available") {
    $("player").src = mediaUrl("media", state.selected);
  } else {
    $("player").removeAttribute("src");
    $("player").load();
  }
  $("player").poster = "";
  $("player").onerror = () => {
    if (state.view === "video")
      showMediaError(
        "浏览器无法解码该视频，或源文件已不可用。可先查看证据截图和检查原因。",
      );
  };
  state.view = "video";
  $("raw-report").href =
    `/api/report/${encodeURIComponent(state.selected)}?snapshot=${encodeURIComponent(state.batch.snapshot)}`;
  const evidence = a.evidence || [];
  $("evidence-count").textContent = evidence.length;
  const orderedEvidence = evidence
    .map((e, i) => ({ e, i }))
    .sort((a, b) => a.e.offset_s - b.e.offset_s);
  $("evidence-strip").innerHTML = evidence.length
    ? orderedEvidence
        .map(({ e, i }) => {
          const sample = (a.samples || [])[e.sample_index];
          const problem =
            sample &&
            (sample.quality?.black ||
              sample.quality?.blur ||
              sample.quality?.overexposed);
          return `<button class="evidence-item" data-evidence="${i}" aria-label="查看 ${time(e.offset_s, true)} 的证据"><img src="${evidenceUrl(state.selected, i)}" alt="${time(e.offset_s, true)} 的抽样截图" loading="lazy">${problem ? '<i class="evidence-dot"></i>' : ""}<span>${time(e.offset_s, true)}</span></button>`;
        })
        .join("")
    : '<span class="metric-help">没有证据截图。请先查看检查失败原因或重新预检。</span>';
  $("evidence-strip")
    .querySelectorAll("[data-evidence]")
    .forEach((button) =>
      button.addEventListener("click", () => {
        state.evidence = Number(button.dataset.evidence);
        renderEvidence();
        setView("evidence");
        const e = evidence[state.evidence];
        const player = $("player");
        if (finite(e?.offset_s) && Number.isFinite(player.duration)) {
          let origin = player.seekable.length ? player.seekable.start(0) : 0;
          if (
            !origin &&
            finite(meta.start_s) &&
            meta.start_s > 0 &&
            finite(meta.duration_s) &&
            Math.abs(player.duration - meta.duration_s - meta.start_s) < 0.3
          )
            origin = meta.start_s;
          player.currentTime = Math.max(
            0,
            Math.min(player.duration, e.offset_s + origin),
          );
        }
      }),
    );
  const c = a.coverage || {};
  $("coverage-note").textContent =
    `${c.decode === "full" ? "已完成全片解码" : "全片解码未完成"} · 均匀抽样 ${c.uniform_frames || 0} 帧 · 连续窗口 ${c.motion_pairs || 0} 对。样本之间的内容仍未知。`;
  renderEvidence();
  setView("video");
  renderDecision();
  renderMetrics();
}
function showMediaError(message) {
  $("media-error").hidden = false;
  $("media-error-text").textContent = message;
  $("fallback-evidence").hidden = !(
    state.detail?.report.analysis.evidence || []
  ).length;
}
function setView(view) {
  state.view = view;
  $("tab-video").classList.toggle("active", view === "video");
  $("tab-evidence").classList.toggle("active", view === "evidence");
  $("player").hidden = view !== "video";
  $("evidence-view").hidden = view !== "evidence";
  $("evidence-caption").hidden = view !== "evidence";
  $("boxes-control").hidden = view !== "evidence";
  $("media-error").hidden = true;
  if (view === "evidence") {
    $("player").pause();
    if (!(state.detail?.report.analysis.evidence || []).length)
      showMediaError("本次检查没有生成截图。");
  } else if (state.detail?.media_state !== "available") {
    showMediaError(
      state.detail?.media_state === "changed"
        ? "源文件大小已变化，需要重新预检。"
        : "源文件缺失或不可读取，请核对视频路径。",
    );
  } else if ($("player").error)
    showMediaError(
      "浏览器无法解码此视频。可查看证据截图，或使用支持该编码的播放器。",
    );
}
function renderEvidence() {
  const a = state.detail.report.analysis,
    e = (a.evidence || [])[state.evidence];
  $("hand-boxes").replaceChildren();
  if (!e) {
    $("evidence-image").removeAttribute("src");
    return;
  }
  const sample = (a.samples || [])[e.sample_index],
    meta = a.metadata || {};
  $("evidence-image").src = evidenceUrl(state.selected, state.evidence);
  $("evidence-image").onerror = () => {
    if (state.view === "evidence")
      showMediaError("证据截图缺失，请重新检查缓存或重新预检。");
  };
  const handsNote =
    a.hand_status === "complete"
      ? `检出 ${sample?.hands?.length || 0} 只手`
      : "手部检测未完成";
  $("evidence-caption").textContent =
    `距原片起点 ${time(e.offset_s, true)} · 原始 PTS ${Number(e.timestamp_s).toFixed(3)}s · ${handsNote}`;
  $("evidence-strip")
    .querySelectorAll("[data-evidence]")
    .forEach((button) => {
      button.classList.toggle(
        "active",
        Number(button.dataset.evidence) === state.evidence,
      );
    });
  if (meta.width && meta.height) {
    const svg = $("hand-boxes");
    svg.setAttribute("viewBox", `0 0 ${meta.width} ${meta.height}`);
    for (const [i, hand] of (sample?.hands || []).entries()) {
      const [x0, y0, x1, y1] = hand.box;
      const color = hand.usable ? "#53dbb0" : "#f5c777";
      const rect = document.createElementNS(
        "http://www.w3.org/2000/svg",
        "rect",
      );
      for (const [key, value] of Object.entries({
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
        stroke: color,
        fill: "none",
        "stroke-width": Math.max(2, meta.width / 300),
      }))
        rect.setAttribute(key, String(value));
      const label = document.createElementNS(
        "http://www.w3.org/2000/svg",
        "text",
      );
      label.setAttribute("x", String(x0 + 3));
      label.setAttribute("y", String(Math.max(14, y0 - 5)));
      label.setAttribute("font-size", String(Math.max(12, meta.width / 45)));
      label.setAttribute("fill", color);
      label.setAttribute("stroke", "none");
      label.textContent = `手 ${i + 1} · ${hand.native_size_px.join("×")} px`;
      svg.append(rect, label);
    }
  }
  $("hand-boxes").hidden = !$("show-boxes").checked;
}
function renderDecision() {
  const d = state.detail,
    r = d.report,
    outcome = r.routes[state.route],
    machine = d.machine_routes[state.route];
  const aiDeferred = outcome.review?.review_kind === "ai" && outcome.review.decision === "review";
  $("route-badges").innerHTML = Object.keys(routes)
    .map((route) => workflowBadge(r, route, `${routes[route]} · `))
    .join("");
  $("review-summary").innerHTML =
    `当前用途 <b>${routes[state.route]}</b><br>当前流程 ${workflowBadge(r)}<br>质检结论 ${outcomeBadge(outcome)}<br><span>规则判断：${esc(labels[machine.decision])}${outcome.review ? ` · 已有${reviewLabel(outcome.review)}结论` : ""}</span>${workflowStatus(r) === "pending" ? `<p>${state.batch.mode === "report" && outcome.decision === "pass" ? "报告模式只生成候选，暂不打标。" : "自动质检未通过，暂不打标。"}</p>` : ""}${outcome.review ? `<p>${aiDeferred ? "AI 质检待处理 · " : ""}${reviewLabel(outcome.review)}依据：${esc(outcome.review.evidence)}</p>` : ""}`;
  let stored = "";
  try {
    stored = localStorage.getItem("egopipe-reviewer") || "";
  } catch {}
  const draft = state.drafts.get(`${state.selected}:${state.route}`);
  $("reviewer").value = draft?.reviewer ?? stored;
  $("review-reason").value = draft?.evidence || "";
  const canPass = d.can_pass[state.route] && d.can_review;
  const pass = document.querySelector("input[name=decision][value=pass]"),
    exclude = document.querySelector("input[name=decision][value=exclude]");
  pass.disabled = !canPass;
  exclude.disabled = !d.can_review;
  const wanted = draft?.decision || "pass";
  (wanted === "pass" && canPass ? pass : exclude).checked = true;
  $("save-review").disabled = !d.can_review;
  $("reviewer").disabled = !d.can_review;
  $("review-reason").disabled = !d.can_review;
  $("review-constraint").textContent = !d.can_review
    ? "原文件不可用或没有源指纹，暂时不能提交复核。"
    : !canPass
      ? "当前检查条件不足以支持通过。可以记录排除理由，或修复问题后重新预检。"
      : "";
  $("save-note").textContent =
    d.mode === "report"
      ? "可选：手动处理后更新候选结论和历史；报告模式不会发布生产准入清单。"
      : "可选：手动处理时重新核对源文件，随后更新当前批次和准入清单；也可保持待处理。";
  $("form-error").hidden = true;
  const history = d.history
    .filter((h) => h.route === state.route)
    .slice()
    .reverse();
  $("history-count").textContent = history.length;
  $("history-list").innerHTML = history.length
    ? history
        .map(
          (h) =>
            `<div class="history-item"><div><b>${esc(h.reviewer)}</b>${outcomeBadge({decision: h.decision, review: h})}</div><small>${reviewLabel(h)} · ${date(h.reviewed_at)}</small><p>${esc(h.evidence)}</p><small>${h.report_id === r.report_id ? "当前源与规则" : "历史版本记录"} · ${esc(h.rules_revision)}</small></div>`,
        )
        .join("")
    : "<p>还没有质检或复核记录。</p>";
}
function renderMetrics() {
  if (!state.detail) return;
  const r = state.detail.report,
    a = r.analysis,
    values = a.metrics || {},
    denominators = a.denominators || {};
  document
    .querySelectorAll("[data-metric]")
    .forEach((button) =>
      button.classList.toggle(
        "active",
        button.dataset.metric === state.metricGroup,
      ),
    );
  const current = r.routes[state.route],
    codes = [...new Set([...(current.reasons || []), ...(a.issues || [])])];
  $("reasons").innerHTML = codes
    .map(
      (code) =>
        `<span class="reason-pill ${current.decision === "pass" ? "good" : current.decision === "error" ? "danger" : ""}" title="${esc(code)}">${esc(reason(code))}</span>`,
    )
    .join("");
  if (state.metricGroup === "source") {
    const meta = a.metadata || {},
      c = a.coverage || {};
    const entries = [
      ["来源路径", r.source.video_path],
      ["来源 ID", r.source.source_id],
      ["SHA-256", r.source.sha256 || "未取得"],
      ["视频时长", time(meta.duration_s, true)],
      [
        "显示尺寸",
        meta.width && meta.height ? `${meta.width} × ${meta.height}` : "未测",
      ],
      ["平均帧率", finite(meta.fps) ? meta.fps.toFixed(3) : "未测"],
      ["解码覆盖", c.decode === "full" ? "全片解码完成" : "未完成"],
      ["检测帧数", meta.frame_count ?? "未测"],
      [
        "原始起点",
        finite(meta.start_s) ? `${meta.start_s.toFixed(3)}s` : "未测",
      ],
      ["规则版本", r.rules_revision],
      [
        "模型版本",
        a.model
          ? `${a.model.name} ${a.model.version} · ${a.model.device}`
          : "未使用手部模型",
      ],
      ["显示变换", meta.display ? JSON.stringify(meta.display) : "无记录"],
      ["重复来源", (r.duplicate_group || []).join("、") || "无"],
      ["检查时间", date(r.created_at)],
    ];
    $("metrics").innerHTML =
      `<dl class="file-info">${entries.map(([key, value]) => `<dt>${esc(key)}</dt><dd>${esc(value)}</dd>`).join("")}</dl>`;
  } else {
    const denomLabel = {
      uniform_frames: "均匀样本帧",
      detected_hand_instances: "手部实例",
      measurable_contiguous_pairs: "可测连续帧对",
    };
    $("metrics").innerHTML =
      groups[state.metricGroup]
        .map((key) => {
          const [name, type, risk] = metrics[key],
            value = values[key],
            known = finite(value),
            denom = denominators[key];
          const text = known
            ? type === "ratio"
              ? percent(value)
              : value.toFixed(2)
            : "未测";
          const rule =
            state.detail.rules[state.route]?.[key] ||
            state.detail.rules.common?.[key];
          const ruleText = rule
            ? ` · 规则 ${rule.min != null ? "≥ " + (type === "ratio" ? percent(rule.min) : rule.min) : ""}${rule.max != null ? " ≤ " + (type === "ratio" ? percent(rule.max) : rule.max) : ""}`
            : "";
          return `<div class="metric ${known ? "" : "na"}"><div class="metric-label"><span>${esc(name)}</span><strong>${text}</strong></div>${type === "ratio" ? `<div class="metric-bar ${risk ? "risk" : ""}"><i style="width:${known ? Math.max(0, Math.min(100, value * 100)) : 0}%"></i></div>` : ""}<small>${denom ? `${denom.count} 个${denomLabel[denom.kind] || "样本"}` : "没有可用分母"}${esc(ruleText)}</small></div>`;
        })
        .join("") +
      `<p class="metric-help">${state.metricGroup === "motion" ? "运动指标来自连续抽样窗口；静止不等于无效。几何风险仅作参考，不直接排除动作描述。" : state.metricGroup === "hands" ? "未检出手不等于没有手。无手实例时，局部画质保持“未测”；不要求双手同时出现。" : "这些是抽样画面的指标，不是全片问题时长。底层检测阈值仍需业务样本校准。"}</p>`;
  }
  $("distribution").hidden = state.metricGroup === "source";
  const dist = a.distribution || [];
  $("distribution").innerHTML =
    `<div class="distribution-title"><span>手部可用内容的抽样分布</span><small>不推算连续有效时长</small></div><div class="distribution-grid">${[
      "beginning",
      "middle",
      "end",
    ]
      .map((part, i) => {
        const value = dist.find((d) => d.part === part);
        return `<div class="distribution-cell">${["开头 1/3", "中间 1/3", "结尾 1/3"][i]}<b>${percent(value?.hand_usable_ratio)}</b><small>${value?.uniform_frames || 0} 个均匀样本</small></div>`;
      })
      .join("")}</div>`;
}
async function saveReview(event) {
  event.preventDefault();
  if (!state.detail || state.saving) return;
  const d = state.detail,
    r = d.report,
    route = state.route,
    id = state.selected;
  const reviewer = $("reviewer").value.trim(),
    evidence = $("review-reason").value.trim(),
    decision = document.querySelector("input[name=decision]:checked")?.value;
  if (!reviewer || !evidence) {
    $("form-error").textContent = "请填写复核人和判断依据。";
    $("form-error").hidden = false;
    return;
  }
  rememberDraft();
  state.saving = true;
  $("save-review").disabled = true;
  $("save-review").textContent = "正在核对源文件…";
  $("form-error").hidden = true;
  document.querySelector(".shell").inert = true;
  try {
    await api("/api/review", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Precheck-CSRF": state.batch.csrf_token,
      },
      body: JSON.stringify({
        snapshot: state.batch.snapshot,
        report_id: r.report_id,
        source_sha256: r.source.sha256,
        rules_revision: r.rules_revision,
        route,
        decision,
        reviewer,
        evidence,
        review_kind: "human",
      }),
    });
    try {
      localStorage.setItem("egopipe-reviewer", reviewer);
    } catch {}
    state.drafts.delete(`${id}:${route}`);
    $("review-reason").value = "";
    toast(`${routes[route]}复核已保存：${labels[decision]}`);
    await refresh();
  } catch (e) {
    $("form-error").textContent =
      e.status === 409 ? `${e.message}。刷新后草稿仍会保留。` : e.message;
    $("form-error").hidden = false;
  } finally {
    state.saving = false;
    document.querySelector(".shell").inert = false;
    $("save-review").disabled = !state.detail?.can_review;
    $("save-review").innerHTML = icon("check") + "保存复核结论";
  }
}
function moveVideo(delta) {
  const rows = filtered(),
    index = rows.findIndex((r) => r.source_id === state.selected),
    next = rows[index + delta];
  if (next) {
    state.page = Math.floor((index + delta) / state.pageSize);
    selectVideo(next.source_id);
  }
}
for (const button of document.querySelectorAll("[data-status]"))
  button.addEventListener("click", () => {
    state.status = button.dataset.status;
    state.diagnostic = "all";
    $("diagnostic-kind").value = "all";
    state.page = 0;
    applyFilter();
  });
for (const button of document.querySelectorAll("[data-route]"))
  button.addEventListener("click", () => {
    rememberDraft();
    state.route = button.dataset.route;
    state.page = 0;
    applyFilter();
    if (state.detail) {
      renderDecision();
      renderMetrics();
    }
  });
for (const button of document.querySelectorAll("[data-metric]"))
  button.addEventListener("click", () => {
    state.metricGroup = button.dataset.metric;
    renderMetrics();
  });
$("nav-all").addEventListener("click", () => {
  location.hash = "precheck";
  state.status = "all";
  state.diagnostic = "all";
  $("diagnostic-kind").value = "all";
  state.page = 0;
  applyFilter();
});
$("nav-review").addEventListener("click", () => {
  location.hash = "precheck";
  state.status = "pending";
  state.diagnostic = "all";
  $("diagnostic-kind").value = "all";
  state.page = 0;
  applyFilter();
});
$("diagnostic-kind").addEventListener("change", () => {
  state.diagnostic = $("diagnostic-kind").value;
  state.page = 0;
  applyFilter();
});
$("search").addEventListener("input", () => {
  state.query = $("search").value.trim();
  state.page = 0;
  applyFilter();
});
$("sort").addEventListener("change", () => {
  state.sort = $("sort").value;
  state.page = 0;
  renderList();
});
$("refresh").addEventListener("click", () => {
  rememberDraft();
  refresh();
});
$("prev-page").addEventListener("click", () => {
  state.page--;
  renderList();
});
$("next-page").addEventListener("click", () => {
  state.page++;
  renderList();
});
$("previous-video").addEventListener("click", () => moveVideo(-1));
$("next-video").addEventListener("click", () => moveVideo(1));
$("tab-video").addEventListener("click", () => setView("video"));
$("tab-evidence").addEventListener("click", () => setView("evidence"));
$("fallback-evidence").addEventListener("click", () => setView("evidence"));
$("show-boxes").addEventListener("change", () => {
  $("hand-boxes").hidden = !$("show-boxes").checked;
});
$("review-form").addEventListener("submit", saveReview);
$("export").addEventListener("click", () => {
  if (!state.batch) return;
  const name = exportName($("export-kind").value);
  const a = document.createElement("a");
  a.href = `/api/export/${encodeURIComponent(name)}?snapshot=${encodeURIComponent(state.batch.snapshot)}`;
  a.download = name;
  a.click();
});
$("help").addEventListener("click", () => $("help-dialog").showModal());
$("close-help").addEventListener("click", () => $("help-dialog").close());
const initialQuery = new URLSearchParams(location.search);
const hasInitialHandRun = initialQuery.has("qc_view") || location.hash === "#hand-qc" ||
  (!location.hash && workbenchDefaultModule() !== "caption");
if (!location.hash && (initialQuery.has("run") || initialQuery.has("qc_view"))) {
  location.hash = initialQuery.has("qc_view") || workbenchDefaultModule() !== "caption" ? "hand-qc" : "caption";
} else if (!location.hash && workbenchDefaultModule() !== "precheck") {
  location.hash = workbenchDefaultModule();
}
refresh();

function showModule() {
  const hand = location.hash === "#hand-qc";
  renderBatchContext();
  $("precheck-view").hidden = hand;
  $("hand-qc-view").hidden = !hand;
  $("module-title").textContent = hand ? "手部标注" : "视频质检";
  $("nav-hand-qc").classList.toggle("active", hand);
  $("nav-all").classList.toggle("active", !hand && state.status !== "pending");
  $("nav-review").classList.toggle(
    "active",
    !hand && state.status === "pending",
  );
  $("module-hand-qc").classList.toggle("active", hand);
  $("module-precheck").classList.toggle("active", !hand);
  $("module-hand-qc").setAttribute("aria-pressed", String(hand));
  $("module-precheck").setAttribute("aria-pressed", String(!hand));
  const frame = $("hand-qc-frame");
  if (hand) {
    document
      .querySelectorAll("#precheck-view video")
      .forEach((video) => video.pause());
    if (!frame.getAttribute("src")) {
      const tasks = initialQuery.get("qc_view") === "tasks" || initialQuery.get("qc_tab") === "evaluation";
      const target = new URL(tasks ? "/hand-qc/" : "/hand-qc/review", location.origin);
      if (initialQuery.has("run") && hasInitialHandRun) target.searchParams.set("run", initialQuery.get("run"));
      if (initialQuery.get("qc_tab") === "evaluation") target.hash = "evaluation";
      frame.src = target.pathname + target.search + target.hash;
    }
  } else if (frame.contentWindow) {
    frame.contentWindow.postMessage({ type: "qc-pause" }, location.origin);
  }
}
$("nav-hand-qc").onclick = $("module-hand-qc").onclick = () => {
  location.hash = "hand-qc";
};
$("module-precheck").onclick = () => {
  location.hash = "precheck";
};
window.addEventListener("hashchange", showModule);
window.addEventListener("message", (event) => {
  const frame = $("hand-qc-frame");
  if (event.origin !== location.origin || event.source !== frame.contentWindow ||
      event.data?.type !== "qc-context" || !["review", "tasks"].includes(event.data.view) ||
      !/^[A-Za-z0-9-]+$/.test(event.data.run || "")) return;
  if (location.hash !== "#hand-qc") return;
  if (Number.isSafeInteger(event.data.sources) && event.data.sources >= 0) {
    handBatchContext = {run: event.data.run, sources: event.data.sources};
    renderBatchContext();
  }
  const target = new URL(location.href);
  target.searchParams.set("run", event.data.run);
  target.searchParams.set("qc_view", event.data.view);
  if (event.data.view === "review") target.searchParams.delete("qc_tab");
  history.replaceState(null, "", target.pathname + target.search + target.hash);
});
showModule();
