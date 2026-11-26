let apiBase = localStorage.getItem("cv_api_base") || "";
let streamActive = false;
let telemetryTimer = null;

function apiUrl(path) {
  const cleanBase = apiBase.replace(/\/+$/, "");
  return `${cleanBase}${path}`;
}

async function fetchJSON(path, opts = {}) {
  const res = await fetch(apiUrl(path), opts);
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`HTTP ${res.status}: ${errText}`);
  }
  return res.json();
}

// Tabs switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Configurable backend URL (for Vercel frontend -> local/tunneled backend)
const apiInput = document.getElementById("api-base-input");
apiInput.value = apiBase;
document.getElementById("save-api-btn").addEventListener("click", () => {
  apiBase = apiInput.value.trim();
  localStorage.setItem("cv_api_base", apiBase);
  loadHealth();
});

async function loadHealth() {
  const wrap = document.getElementById("cap-badges");
  try {
    const data = await fetchJSON("/api/health");
    const c = data.capabilities;
    const badges = [
      { label: `OpenCV ${c.opencv_version}`, ok: true },
      { label: c.yolo_available ? "YOLOv8 Ready" : "YOLO Missing", ok: c.yolo_available },
      { label: c.haar_available ? "Haar Cascade Ready" : "Haar Missing", ok: c.haar_available },
      { label: c.tesseract_available ? "Tesseract OCR Ready" : "Tesseract Binary Not Installed", ok: c.tesseract_available },
      { label: "Scikit-learn + Matplotlib", ok: true },
    ];
    wrap.innerHTML = badges
      .map((b) => `<span class="badge ${b.ok ? "ok" : "warn"}">${b.label}</span>`)
      .join("");

    if (data.sample_images?.length) {
      const sel = document.getElementById("img-sample-select");
      sel.innerHTML = data.sample_images.map((s) => `<option value="${s}">Sample: ${s}</option>`).join("");
    }
    if (data.sample_videos?.length) {
      const vsel = document.getElementById("vid-sample-select");
      vsel.innerHTML = data.sample_videos.map((v) => `<option value="${v}">Sample: ${v}</option>`).join("");
    }
  } catch (err) {
    wrap.innerHTML = `<span class="badge warn">Backend Offline (${err.message})</span>`;
  }
}

// Live Stream Controls
function collectStreamConfig(includeSource = false) {
  const payload = {
    enhancement_mode: document.getElementById("live-enhancement").value,
    bg_method: document.getElementById("live-bg-method").value,
    enable_yolo: document.getElementById("tog-yolo").checked,
    enable_tracking: document.getElementById("tog-tracking").checked,
    enable_motion: document.getElementById("tog-motion").checked,
    enable_optical_flow: document.getElementById("tog-flow").checked,
    enable_haar: document.getElementById("tog-haar").checked,
    privacy_blur: document.getElementById("tog-blur").checked,
    enable_segmentation: document.getElementById("tog-seg").checked,
    enable_ocr: document.getElementById("tog-ocr").checked,
    yolo_conf: parseFloat(document.getElementById("live-yolo-conf").value),
  };
  if (includeSource) {
    payload.source_mode = document.getElementById("live-source-select").value;
  }
  return payload;
}

async function pushStreamConfig(includeSource = false) {
  try {
    await fetchJSON("/api/stream/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectStreamConfig(includeSource)),
    });
  } catch (e) {
    console.warn("Config sync failed:", e);
  }
}

[
  "live-enhancement", "live-bg-method", "tog-yolo", "tog-tracking",
  "tog-motion", "tog-flow", "tog-haar", "tog-blur", "tog-seg", "tog-ocr"
].forEach((id) => {
  document.getElementById(id).addEventListener("change", () => pushStreamConfig(false));
});

document.getElementById("live-yolo-conf").addEventListener("input", (e) => {
  document.getElementById("live-conf-val").textContent = e.target.value;
});
document.getElementById("live-yolo-conf").addEventListener("change", () => pushStreamConfig(false));
document.getElementById("live-source-select").addEventListener("change", () => pushStreamConfig(true));

async function pollTelemetry(includeChart = false) {
  if (!streamActive && !includeChart) return;
  try {
    const data = await fetchJSON("/api/stream/telemetry");
    const t = data.telemetry;
    if (t && t.frame_index) {
      document.getElementById("kpi-fps").textContent = t.fps?.toFixed(1) ?? "0.0";
      document.getElementById("kpi-objects").textContent = t.object_count ?? 0;
      document.getElementById("kpi-tracks").textContent = t.track_count ?? 0;
      document.getElementById("kpi-faces").textContent = t.face_count ?? 0;
      document.getElementById("kpi-motion").textContent = `${t.motion_score ?? 0}%`;
      document.getElementById("kpi-scene").textContent = t.scene_profile || "--";
      if (t.ocr_text) {
        document.getElementById("ocr-live-box").innerHTML = `OCR Text: <strong>${t.ocr_text}</strong>`;
      }
      if (t.events?.length) {
        document.getElementById("event-log-list").innerHTML = t.events
          .map((ev) => `<li><strong>[${ev.timestamp}] ${ev.type}:</strong> ${ev.message}</li>`)
          .join("");
      }
    }
    if (data.matplotlib_report) {
      document.getElementById("live-matplotlib-chart").src = data.matplotlib_report;
    }
  } catch (e) {
    console.warn("Telemetry error:", e);
  }
}

const streamImg = document.getElementById("live-stream-img");
const placeholder = document.getElementById("stream-placeholder");
const toggleBtn = document.getElementById("toggle-stream-btn");

toggleBtn.addEventListener("click", async () => {
  if (!streamActive) {
    await pushStreamConfig(true);
    streamActive = true;
    streamImg.src = apiUrl(`/api/stream?t=${Date.now()}`);
    streamImg.classList.add("active");
    placeholder.style.display = "none";
    toggleBtn.textContent = "Stop Stream";
    telemetryTimer = setInterval(() => pollTelemetry(false), 1200);
  } else {
    streamActive = false;
    streamImg.src = "";
    streamImg.classList.remove("active");
    placeholder.style.display = "block";
    toggleBtn.textContent = "Start Stream";
    clearInterval(telemetryTimer);
  }
});

document.getElementById("refresh-chart-btn").addEventListener("click", () => pollTelemetry(true));

document.getElementById("snapshot-btn").addEventListener("click", async () => {
  try {
    const res = await fetchJSON("/api/snapshot", { method: "POST" });
    alert(`Snapshot saved to outputs/${res.filename}`);
  } catch (err) {
    alert(`Snapshot failed: ${err.message}`);
  }
});

// TAB 2: Image Analysis Lab
document.getElementById("run-image-btn").addEventListener("click", async () => {
  const fileInput = document.getElementById("img-file-input");
  const sampleName = document.getElementById("img-sample-select").value;
  const formData = new FormData();

  if (fileInput.files.length > 0) {
    formData.append("file", fileInput.files[0]);
  } else {
    formData.append("sample_name", sampleName);
  }

  const cfg = {
    enhancement_mode: document.getElementById("img-enhancement").value,
    gamma: parseFloat(document.getElementById("img-gamma").value),
    canny_low: parseInt(document.getElementById("img-canny-low").value, 10),
    canny_high: parseInt(document.getElementById("img-canny-high").value, 10),
    kmeans_clusters: parseInt(document.getElementById("img-kmeans").value, 10),
    yolo_conf: parseFloat(document.getElementById("img-yolo-conf").value),
    privacy_blur: document.getElementById("img-privacy-blur").checked,
  };
  formData.append("config_json", JSON.stringify(cfg));

  const gallery = document.getElementById("image-gallery");
  gallery.innerHTML = `<div class="card">Running all CV modules (OpenCV + HOG + Scikit-learn + Haar + YOLOv8 + Tesseract + Matplotlib)...</div>`;

  try {
    const data = await fetchJSON("/api/analyze-image", { method: "POST", body: formData });
    renderImageAnalysis(data);
  } catch (err) {
    gallery.innerHTML = `<div class="card">Error: ${err.message}</div>`;
  }
});

function renderImageAnalysis(data) {
  const m = data.metrics;
  const imgs = data.images;
  const summary = document.getElementById("image-metrics-summary");

  summary.innerHTML = `
    <div class="metric-box">
      <h4>1. Image Processing</h4>
      <p>Mode: <strong>${m.image_processing.enhancement_mode}</strong></p>
      <p>Contrast Std: ${m.image_processing.contrast_std_before} → <strong>${m.image_processing.contrast_std_after}</strong></p>
      <p>Sharpness: ${m.image_processing.sharpness_laplacian_before} → <strong>${m.image_processing.sharpness_laplacian_after}</strong></p>
    </div>
    <div class="metric-box">
      <h4>2. Segmentation</h4>
      <p>Otsu Threshold: <strong>${m.segmentation.otsu_threshold}</strong></p>
      <p>Edge Density: <strong>${m.segmentation.edge_density_percent}%</strong></p>
      <p>Regions: <strong>${m.segmentation.segmented_regions_count}</strong></p>
    </div>
    <div class="metric-box">
      <h4>3. Feature Extraction & ML</h4>
      <p>HOG Vector Dim: <strong>${m.feature_extraction.hog_vector_dim}</strong></p>
      <p>ORB Keypoints: <strong>${m.feature_extraction.orb_keypoints}</strong></p>
      <p>Scene (Scikit-learn): <strong>${m.feature_extraction.sklearn_scene_profile}</strong></p>
    </div>
    <div class="metric-box">
      <h4>4 & 5. Haar & YOLOv8</h4>
      <p>Haar Faces: <strong>${m.face_detection.face_count}</strong> (Eyes: ${m.face_detection.eye_count})</p>
      <p>YOLO Detections: <strong>${m.object_detection.detection_count}</strong></p>
      <p>Classes: <strong>${Object.keys(m.object_detection.class_counts || {}).join(", ") || "None"}</strong></p>
    </div>
    <div class="metric-box">
      <h4>8. Tesseract OCR (${data.latency_ms} ms total)</h4>
      <p>Status: <strong>${m.ocr.available ? "Active" : "Binary Missing"}</strong></p>
      <p>Words: <strong>${m.ocr.word_count}</strong></p>
      <p>Text: <strong>${m.ocr.extracted_text || m.ocr.error || "None"}</strong></p>
    </div>
  `;

  const stages = [
    ["Unified Composite Output (YOLO + Haar + OCR)", imgs.composite, false],
    ["Module 1: Original Resized", imgs.original, false],
    ["Module 1: Grayscale Conversion", imgs.grayscale, false],
    ["Module 1: Enhanced Image", imgs.enhanced, false],
    ["Module 2: Canny Edge Detection", imgs.canny_edges, false],
    ["Module 2: Sobel Gradient Magnitude", imgs.sobel_edges, false],
    ["Module 2: Otsu Threshold Mask", imgs.otsu_mask, false],
    ["Module 2: Adaptive Threshold Mask", imgs.adaptive_mask, false],
    ["Module 2: K-Means Color Segmentation", imgs.kmeans_segmented, false],
    ["Module 2: Contour Object Segmentation", imgs.contour_overlay, false],
    ["Module 3: HOG Gradient Descriptor", imgs.hog_visualization, false],
    ["Module 3: ORB Keypoints Overlay", imgs.orb_overlay, false],
    ["Module 4: Viola-Jones Haar Face Detection", imgs.face_detection, false],
    ["Module 5: Ultralytics YOLOv8 Detections", imgs.yolo_detection, false],
    ["Module 8: Tesseract OCR Bounding Boxes", imgs.ocr_overlay, false],
    ["Module 9: Matplotlib Surveillance Analytics Report", imgs.matplotlib_report, true],
  ];

  document.getElementById("image-gallery").innerHTML = stages
    .map(
      ([title, src, wide]) => `
      <div class="stage-card ${wide ? "wide" : ""}">
        <header>${title}</header>
        <img src="${src}" alt="${title}" />
      </div>`
    )
    .join("");
}

// TAB 3: Video Batch Processor
document.getElementById("run-video-btn").addEventListener("click", async () => {
  const fileInput = document.getElementById("vid-file-input");
  const sampleName = document.getElementById("vid-sample-select").value;
  const maxFrames = document.getElementById("vid-max-frames").value;
  const status = document.getElementById("video-status");
  const panel = document.getElementById("video-results-panel");

  const formData = new FormData();
  if (fileInput.files.length > 0) {
    formData.append("file", fileInput.files[0]);
  } else {
    formData.append("sample_name", sampleName);
  }
  formData.append("max_frames", maxFrames);

  status.textContent = "Processing video frames across YOLO, Motion/Optical Flow, Kalman Tracker, Haar, OCR, and Matplotlib...";
  panel.classList.add("hidden");

  try {
    const data = await fetchJSON("/api/analyze-video", { method: "POST", body: formData });
    status.textContent = `Completed ${data.frames_processed} frames successfully.`;
    panel.classList.remove("hidden");

    document.getElementById("video-metrics-grid").innerHTML = `
      <div class="metric-box"><h4>Frames Processed</h4><p><strong>${data.frames_processed}</strong></p></div>
      <div class="metric-box"><h4>Peak Active Tracks</h4><p><strong>${data.peak_active_tracks}</strong></p></div>
      <div class="metric-box"><h4>Peak Haar Faces</h4><p><strong>${data.peak_faces_detected}</strong></p></div>
      <div class="metric-box"><h4>Class Counts</h4><p><strong>${JSON.stringify(data.aggregate_class_detections)}</strong></p></div>
      <div class="metric-box"><h4>OCR Text Hits</h4><p><strong>${data.ocr_texts_detected.join(" | ") || "None"}</strong></p></div>
    `;
    document.getElementById("download-video-link").href = apiUrl(data.output_video_url);
    document.getElementById("video-matplotlib-chart").src = data.matplotlib_report;
  } catch (err) {
    status.textContent = `Video processing failed: ${err.message}`;
  }
});

loadHealth();
