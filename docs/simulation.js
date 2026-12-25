// All scores come from the published runs. Switching steps reads a saved result.
(() => {
  "use strict";
  const byId = id => document.getElementById(id);
  const panel = JSON.parse(byId("profiles").textContent);
  const selector = byId("drug");
  const steps = Array.from(document.querySelectorAll('input[name="step"]'));
  const params = new URLSearchParams(location.search);
  if (panel.some(row => row.id === params.get("drug"))) selector.value = params.get("drug");
  const step = steps.find(input => input.value === params.get("step"));
  if (step) step.checked = true;

  function textElement(tag, text) {
    const element = document.createElement(tag);
    element.textContent = text;
    return element;
  }

  function count(id, number) {
    byId(id).replaceChildren(String(number), textElement("small", " / " + panel.length));
  }

  function renderCounts(key) {
    const scores = panel.map(row => row.values[key]);
    const both = panel.filter(row => row.values[key].every(n => n > 0));
    count("high-count", scores.filter(pair => pair[0] > 0).length);
    count("low-count", scores.filter(pair => pair[1] > 0).length);
    count("both-count", both.length);
    const matches = byId("matches");
    const note = both.length ? "Closer at both concentrations" : "No medicine moved closer at both concentrations.";
    matches.replaceChildren(textElement("p", note));
    for (const row of both) {
      const button = textElement("button", row.name);
      button.type = "button";
      button.value = row.id;
      button.addEventListener("click", () => {
        selector.value = row.id;
        renderMedicine(key);
        selector.focus();
      });
      matches.append(button);
    }
  }

  function percentage(value) {
    const sign = value > 0 ? "+" : value < 0 ? "−" : "";
    const score = Math.abs(value);
    const pct = score > 0 && score < 0.00005 ? "<0.0001" : score.toFixed(4);
    return sign + pct + "%";
  }

  function modelTable(row, key) {
    byId("fit-title").textContent = row.name + " · " +
      steps.find(input => input.value === key).parentElement.textContent.trim();
    const entries = row.runs.map(run => {
      const [high, low] = run[key];
      const tr = document.createElement("tr");
      const label = textElement("th", run.fold + " · " + run.seed);
      label.scope = "row";
      tr.append(label, textElement("td", percentage(high)), textElement("td", percentage(low)),
        textElement("td", Math.min(high, low) > 0 ? "Yes" : "No"));
      return tr;
    });
    byId("fit-rows").replaceChildren(...entries);
  }

  function reading(name, concentration, value, max) {
    const line = document.createElement("div");
    const term = value > 0 ? "closer" : value < 0 ? "farther" : "unchanged";
    const score = Math.abs(value);
    line.append(textElement("span", name + " · " + concentration + " µM"),
      textElement("strong", percentage(value) + " " + term));
    const track = document.createElement("div");
    track.className = "sim-track";
    track.setAttribute("aria-hidden", "true");
    const bar = document.createElement("span");
    bar.className = term;
    bar.style.width = (max ? 50 * score / max : 0) + "%";
    track.append(bar);
    line.append(track);
    return line;
  }

  function renderMedicine(key) {
    const row = panel.find(item => item.id === selector.value);
    const [high, low] = row.values[key];
    // Keep the scale constant for this medicine as the assumed shift changes.
    const max = Math.max(...Object.values(row.values).flat().map(Math.abs));
    byId("movement").replaceChildren(
      reading("Higher", row.levels[0], high, max),
      reading("Lower", row.levels[1], low, max));
    modelTable(row, key);
    byId("fit-count").textContent = row.fits[key] + " of 6 models moved closer at both levels.";
    byId("outcome").textContent = "At the planned step and higher level, " + row.name +
      " ranked " + row.rank + " of " + panel.length +
      " with ParticleGAN and " + row.control + " with a simple average. " +
      (row.average ? "The average moved closer at both levels." : "The average missed at least one level.");
    byId("screen-status").textContent =
      (row.match ? "Met the independent gene pattern check." : "Missed the independent gene pattern check.") +
      " " + row.growth + "." + (row.hold ? " Drug form needs review." : "");
    const link = new URLSearchParams({drug: row.id, step: key});
    if (byId("fit-detail").open) link.set("runs", "1");
    byId("selection-link").href = "?" + link + "#explore";
    for (const button of byId("matches").querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.value === row.id));
    }
  }

  const activeStep = () => steps.find(input => input.checked).value;
  function refresh() {
    renderCounts(activeStep());
    renderMedicine(activeStep());
  }
  byId("steps").addEventListener("change", refresh);
  selector.addEventListener("change", () => renderMedicine(activeStep()));
  byId("fit-detail").addEventListener("toggle", () => renderMedicine(activeStep()));
  window.addEventListener("pageshow", refresh);
  refresh();
  byId("fit-detail").open = params.get("runs") === "1";
  byId("steps").hidden = false;
  byId("compound").hidden = false;
})();
