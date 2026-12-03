(() => {
  "use strict";

  const palette = {
    teal: "#159b89",
    tealSoft: "rgba(21, 155, 137, 0.13)",
    coral: "#e88875",
    blue: "#7098c6",
    ink: "#354b5e",
    muted: "#8795a3",
    grid: "#edf1f3",
  };
  const featureLabels = {
    age: "Age",
    sex: "Sex",
    cp: "Chest pain type",
    trestbps: "Resting blood pressure",
    chol: "Serum cholesterol",
    fbs: "Fasting blood sugar flag",
    restecg: "Resting ECG",
    thalach: "Maximum heart rate",
    exang: "Exercise-induced angina",
    oldpeak: "ST depression",
    slope: "ST segment slope",
  };
  const charts = {};
  let latestResult = null;
  let analyticsData = null;

  const centerLabelPlugin = {
    id: "centerLabel",
    afterDraw(chart, _args, options) {
      if (!options || !options.lines || chart.config.type !== "doughnut") return;
      const { ctx, chartArea } = chart;
      if (!chartArea) return;
      const x = (chartArea.left + chartArea.right) / 2;
      const y = (chartArea.top + chartArea.bottom) / 2;
      ctx.save();
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = options.color || "#20384e";
      ctx.font = `800 ${options.size || 19}px Manrope, sans-serif`;
      ctx.fillText(options.lines[0], x, y - 5);
      if (options.lines[1]) {
        ctx.fillStyle = "#8b99a5";
        ctx.font = "600 8px 'DM Sans', sans-serif";
        ctx.fillText(options.lines[1], x, y + 12);
      }
      ctx.restore();
    },
  };

  if (window.Chart) {
    Chart.register(centerLabelPlugin);
    Chart.defaults.font.family = "'DM Sans', sans-serif";
    Chart.defaults.color = palette.muted;
    Chart.defaults.animation.duration = 650;
  }

  function makeChart(canvasId, config) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !window.Chart) return null;
    if (charts[canvasId]) charts[canvasId].destroy();
    charts[canvasId] = new Chart(canvas, config);
    return charts[canvasId];
  }

  function chartUnavailable() {
    const error = document.getElementById("analytics-error");
    error.hidden = false;
    error.textContent = "Interactive charts need a connection to load Chart.js. The form and saved-model output remain available.";
  }

  function renderAnalytics(data) {
    analyticsData = data;
    const dataset = data.dataset;
    document.querySelector('[data-stat="records"]').textContent = dataset.records.toLocaleString();
    document.querySelector('[data-stat="sources"]').textContent = dataset.source_count.toLocaleString();
    document.querySelector('[data-stat="class-one"]').textContent = dataset.class_counts["1"].toLocaleString();

    if (!window.Chart) {
      chartUnavailable();
      return;
    }

    const classZero = dataset.class_counts["0"];
    const classOne = dataset.class_counts["1"];
    makeChart("target-chart", {
      type: "doughnut",
      data: {
        labels: ["Class 0 · no-disease label", "Class 1 · disease-present label"],
        datasets: [{
          data: [classZero, classOne],
          backgroundColor: [palette.teal, palette.coral],
          borderWidth: 0,
          hoverOffset: 6,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "76%",
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (context) => ` ${context.label}: ${context.raw.toLocaleString()} records` } },
          centerLabel: { lines: [dataset.records.toLocaleString(), "records"], size: 20 },
        },
      },
    });

    document.getElementById("target-legend").replaceChildren(
      legendItem(palette.teal, "Class 0", classZero),
      legendItem(palette.coral, "Class 1", classOne),
    );

    makeChart("source-chart", {
      type: "bar",
      data: {
        labels: dataset.sources.map((source) => source.name),
        datasets: [{
          label: "Records",
          data: dataset.sources.map((source) => source.records),
          backgroundColor: [palette.teal, "#61b8a9", "#89cec0", "#b4e1d8"],
          borderRadius: 5,
          maxBarThickness: 38,
        }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { beginAtZero: true, grid: { color: palette.grid }, border: { display: false }, ticks: { precision: 0, font: { size: 8 } } },
          y: { grid: { display: false }, border: { display: false }, ticks: { font: { size: 8 } } },
        },
      },
    });

    makeChart("age-chart", {
      type: "bar",
      data: {
        labels: dataset.age_distribution.map((group) => group.group),
        datasets: [
          { label: "Class 0", data: dataset.age_distribution.map((group) => group.class_0), backgroundColor: palette.teal, borderRadius: 4, maxBarThickness: 28 },
          { label: "Class 1", data: dataset.age_distribution.map((group) => group.class_1), backgroundColor: palette.coral, borderRadius: 4, maxBarThickness: 28 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { position: "bottom", labels: { usePointStyle: true, pointStyle: "circle", boxWidth: 7, boxHeight: 7, padding: 18, font: { size: 8 } } } },
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { font: { size: 8 } } },
          y: { beginAtZero: true, grid: { color: palette.grid }, border: { display: false }, ticks: { precision: 0, font: { size: 8 } } },
        },
      },
    });

    renderPerformance();
    renderSourcePerformance();
  }

  function legendItem(color, label, value) {
    const item = document.createElement("span");
    item.className = "legend-item";
    const swatch = document.createElement("i");
    swatch.style.backgroundColor = color;
    const text = document.createElement("span");
    text.textContent = `${label} · ${value.toLocaleString()}`;
    item.append(swatch, text);
    return item;
  }

  function renderPerformance() {
    if (!analyticsData || !window.Chart) return;
    const metric = document.getElementById("metric-select").value;
    const rows = analyticsData.validation.summary;
    makeChart("performance-chart", {
      type: "bar",
      data: {
        labels: rows.map((row) => row.Model),
        datasets: [{
          label: metric,
          data: rows.map((row) => row[metric] * 100),
          backgroundColor: rows.map((_row, index) => [palette.teal, palette.blue, palette.coral][index % 3]),
          borderRadius: 5,
          maxBarThickness: 30,
        }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (context) => ` ${context.dataset.label}: ${context.raw.toFixed(1)}%` } },
        },
        scales: {
          x: { min: 0, max: 100, grid: { color: palette.grid }, border: { display: false }, ticks: { callback: (value) => `${value}%`, font: { size: 8 } } },
          y: { grid: { display: false }, border: { display: false }, ticks: { font: { size: 8 } } },
        },
      },
    });
  }

  function renderSourcePerformance() {
    if (!analyticsData || !window.Chart) return;
    const rows = analyticsData.validation.by_source;
    const sources = [...new Set(rows.map((row) => row.Hospital))];
    const models = [...new Set(rows.map((row) => row.Model))];
    const colors = [palette.teal, palette.blue, palette.coral];
    makeChart("source-performance-chart", {
      type: "bar",
      data: {
        labels: sources,
        datasets: models.map((model, index) => ({
          label: model,
          data: sources.map((source) => {
            const result = rows.find((row) => row.Hospital === source && row.Model === model);
            return result ? result.Accuracy * 100 : null;
          }),
          backgroundColor: colors[index % colors.length],
          borderRadius: 3,
          maxBarThickness: 15,
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { position: "bottom", labels: { usePointStyle: true, pointStyle: "circle", boxWidth: 6, boxHeight: 6, padding: 10, font: { size: 7 } } } },
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { maxRotation: 25, minRotation: 0, font: { size: 7 } } },
          y: { min: 0, max: 100, grid: { color: palette.grid }, border: { display: false }, ticks: { callback: (value) => `${value}%`, font: { size: 7 } } },
        },
      },
    });
  }

  async function loadAnalytics() {
    const errorNode = document.getElementById("analytics-error");
    try {
      const response = await fetch("/api/analytics", { headers: { Accept: "application/json" } });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Analytics are unavailable.");
      renderAnalytics(data);
    } catch (error) {
      errorNode.hidden = false;
      errorNode.textContent = `${error.message} Check the project CSV files and reload the page.`;
    }
  }

  function showFormMessage(message) {
    const node = document.getElementById("form-message");
    node.textContent = message;
    node.hidden = false;
  }

  function clearFormMessage() {
    const node = document.getElementById("form-message");
    node.textContent = "";
    node.hidden = true;
  }

  function readFormValues(form) {
    const formData = new FormData(form);
    const values = {};
    for (const [key, value] of formData.entries()) {
      values[key] = Number(value);
    }
    return values;
  }

  function renderResult(result) {
    latestResult = result;
    const panel = document.getElementById("prediction-result");
    const summary = document.getElementById("result-summary");
    const scoreText = document.getElementById("predicted-score-caption");
    const scoreCharts = document.getElementById("result-charts");
    const predictedClass = result.prediction;
    const hasScores = result.class_scores !== null && result.class_scores !== undefined;

    summary.classList.toggle("class-one", predictedClass === 1);
    summary.replaceChildren();
    const title = document.createElement("div");
    title.className = "result-class";
    title.textContent = `Model classified this record as class ${predictedClass}`;
    const detail = document.createElement("p");
    detail.textContent = predictedClass === 1
      ? "In this dataset, class 1 is the disease-present label. This is a model classification only; it does not establish a person’s health status."
      : predictedClass === 0
        ? "In this dataset, class 0 is the no-disease label. This output cannot rule out a condition or replace clinical assessment."
        : "The model returned a dataset class not described by this project’s class 0/1 mapping.";
    summary.append(title, detail);

    scoreCharts.hidden = !hasScores;
    if (hasScores) {
      const score0 = Number(result.class_scores["0"] || 0);
      const score1 = Number(result.class_scores["1"] || 0);
      const predictedScore = result.predicted_score === null ? null : Number(result.predicted_score);
      scoreText.textContent = predictedScore === null
        ? "The model did not return a score for its predicted class."
        : `Model output for class ${predictedClass}: ${predictedScore.toFixed(1)}%.`;
      makeChart("prediction-gauge", {
        type: "doughnut",
        data: {
          labels: ["Predicted class score", "Remaining scale"],
          datasets: [{
            data: [predictedScore === null ? 0 : predictedScore, predictedScore === null ? 100 : 100 - predictedScore],
            backgroundColor: [predictedClass === 1 ? palette.coral : palette.teal, "#edf1f3"],
            borderWidth: 0,
            hoverOffset: 3,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "78%",
          rotation: -90,
          circumference: 360,
          plugins: {
            legend: { display: false },
            tooltip: { callbacks: { label: (context) => context.dataIndex === 0 && predictedScore !== null ? ` Model score: ${predictedScore.toFixed(1)}%` : "" } },
            centerLabel: { lines: [predictedScore === null ? "—" : `${predictedScore.toFixed(1)}%`, "model score"], size: 19 },
          },
        },
      });
      makeChart("prediction-scores", {
        type: "bar",
        data: {
          labels: ["Class 0 · no-disease label", "Class 1 · disease-present label"],
          datasets: [{
            label: "Model score",
            data: [score0, score1],
            backgroundColor: [palette.teal, palette.coral],
            borderRadius: 4,
            maxBarThickness: 25,
          }],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: { callbacks: { label: (context) => ` Model score: ${context.raw.toFixed(1)}%` } },
          },
          scales: {
            x: { min: 0, max: 100, grid: { color: palette.grid }, border: { display: false }, ticks: { callback: (value) => `${value}%`, font: { size: 8 } } },
            y: { grid: { display: false }, border: { display: false }, ticks: { font: { size: 8 } } },
          },
        },
      });
    } else {
      scoreText.textContent = "";
    }

    const list = document.getElementById("submitted-values");
    list.replaceChildren();
    for (const [name, value] of Object.entries(result.features)) {
      const item = document.createElement("div");
      item.className = "feature-value-item";
      const label = document.createElement("span");
      label.textContent = featureLabels[name] || name;
      const fieldValue = document.createElement("strong");
      fieldValue.textContent = String(value);
      item.append(label, fieldValue);
      list.append(item);
    }

    panel.hidden = false;
    panel.scrollIntoView({ behavior: "smooth", block: "start" });
    document.getElementById("result-heading").focus({ preventScroll: true });
  }

  async function submitAssessment(event) {
    event.preventDefault();
    clearFormMessage();
    const form = event.currentTarget;
    if (!form.reportValidity()) return;

    const button = document.getElementById("submit-assessment");
    const originalText = button.innerHTML;
    button.disabled = true;
    button.textContent = "Processing…";
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(readFormValues(form)),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "The model could not generate an output.");
      renderResult(result);
    } catch (error) {
      showFormMessage(error.message || "The model could not generate an output. Please try again.");
    } finally {
      button.disabled = false;
      button.innerHTML = originalText;
    }
  }

  async function downloadReport() {
    if (!latestResult) return;
    const button = document.getElementById("download-report");
    button.disabled = true;
    try {
      const response = await fetch("/api/report", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/csv, application/json" },
        body: JSON.stringify(latestResult),
      });
      if (!response.ok) {
        const error = await response.json();
        throw new Error(error.error || "The CSV report could not be generated.");
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "heart_disease_model_output.csv";
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    } catch (error) {
      showFormMessage(error.message || "The CSV report could not be generated.");
    } finally {
      button.disabled = false;
    }
  }

  function initNavigation() {
    const sidebar = document.getElementById("sidebar");
    const scrim = document.getElementById("sidebar-scrim");
    const toggle = document.getElementById("menu-toggle");
    const closeMenu = () => {
      sidebar.classList.remove("open");
      scrim.classList.remove("visible");
      toggle.setAttribute("aria-expanded", "false");
    };
    toggle.addEventListener("click", () => {
      const isOpen = sidebar.classList.toggle("open");
      scrim.classList.toggle("visible", isOpen);
      toggle.setAttribute("aria-expanded", String(isOpen));
    });
    scrim.addEventListener("click", closeMenu);
    sidebar.querySelectorAll(".nav-link").forEach((link) => {
      link.addEventListener("click", () => {
        sidebar.querySelectorAll(".nav-link").forEach((item) => item.classList.remove("active"));
        link.classList.add("active");
        closeMenu();
      });
    });
    document.getElementById("metric-select").addEventListener("change", renderPerformance);
  }

  document.getElementById("assessment-form").addEventListener("submit", submitAssessment);
  document.getElementById("assessment-form").addEventListener("reset", () => {
    clearFormMessage();
    document.getElementById("prediction-result").hidden = true;
    latestResult = null;
  });
  document.getElementById("download-report").addEventListener("click", downloadReport);
  initNavigation();
  loadAnalytics();
})();
