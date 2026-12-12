import {
  comparisonDesign,
  dateFormatter,
  dayFormatter,
  formatTemperature,
  formatTime,
  stationClock,
  clockFormatter,
  isNumeric,
  pairCodes,
  shiftDate,
  weatherNames,
} from "./weather-domain.mjs?v=dry-rainy-snowy-pairs-v5";

const getElement = (id) => document.getElementById(id),
  picker = getElement("pick-date"),
  slider = getElement("unit-slider");
const modelInputs = document.querySelectorAll(".models input");
const months = new Map();
const version = "dry-rainy-snowy-pairs-v5";
const grouped = "Sunny and cloudy grouped as dry.";
const icon = (name) => `<svg class="icon" aria-hidden="true"><use href="./static/icons.svg#${name}"/></svg>`;

for (const panel of ["baseline", "advanced", "actual"]) {
  const observed = panel === "actual";
  const results = observed
    ? `<div class="coverage" title="Temperature coverage">
         ${icon("clock")}<span id="actual-hours"></span>
         <span class="track"><i id="coverage-bar"></i></span><b id="coverage-value"></b>
       </div>`
    : `<div class="probs" id="${panel}-probs" role="group" aria-label="Weather probabilities"></div>`;
  document.querySelector("." + panel).insertAdjacentHTML("beforeend", `
    <div class="reading">
      <div class="temperature" title="Daily mean temperature">
        <span id="${panel}-temp">—</span><small data-temperature-unit>°F</small>
      </div>
      <svg class="sky" aria-hidden="true"><use id="${panel}-sky" href="./static/icons.svg#sky-none"/></svg>
      <div class="weather">
        <span id="${panel}-weather">—</span>
        ${observed ? "" : `<span id="${panel}-match"></span><span class="delta" id="${panel}-delta" title="Forecast minus observed"></span>`}
      </div>
    </div>
    ${results}
  `);
}

let manifest,
  selected,
  chosenPair,
  archiveNote = "",
  feedNote = "",
  unit = "F",
  sequence = 0,
  refreshing = false;
const joinStatus = (...items) => items.filter(Boolean).join(" ");

function updateText(prefix, fields) {
  for (const [key, value] of Object.entries(fields)) {
    const node = getElement(prefix + key),
      text = String(value ?? "—");
    if (node.textContent !== text) node.textContent = text;
  }
}

function renderPage() {
  const now = new Date(),
    today = stationClock(now),
    pending = picker.value >= today.date;
  const tomorrowDate = shiftDate(today.date, 1);
  const tomorrowRecord = manifest?.forecasts.find((row) => row.target_date === tomorrowDate);
  const forecastsByPanel = {};
  for (const [panel, record, leads] of [
    ["comparison", selected, [1]],
    ["tomorrow", tomorrowRecord, today.hour >= 20 ? [1, 2] : [2]],
  ]) {
    if (!record) continue;
    let candidates = record.forecasts ?? [];
    if (panel === "comparison") {
      const comparison = record.comparison;
      candidates = ["live", "backtest"].includes(comparison?.kind) ? [comparison] : [];
    }
    for (const lead of leads) {
      const eligible = candidates.filter((forecast) => {
        const issue = Date.parse(forecast.issue_time);
        return (
          forecast.lead_days === lead &&
          issue <= now &&
          stationClock(issue).date === shiftDate(record.target_date, -lead) &&
          (forecast.kind !== "live" || Date.parse(forecast.published_at) <= now)
        );
      });
      eligible.sort(
        (a, b) =>
          Number(b.kind === "live") - Number(a.kind === "live") ||
          Date.parse(b.published_at ?? b.issue_time) - Date.parse(a.published_at ?? a.issue_time),
      );
      if (eligible.length) {
        forecastsByPanel[panel] = eligible[0];
        break;
      }
    }
  }

  const record = forecastsByPanel.comparison;
  const tomorrowForecast = forecastsByPanel.tomorrow;
  const pair =
    manifest?.design === comparisonDesign && record?.design === comparisonDesign ? record : null;
  const backtest = pair?.kind === "backtest",
    actual = pending ? null : selected?.actual;
  const validDay = picker.value && picker.validity.valid;
  getElement("tomorrow-date").dateTime = tomorrowDate;
  document.querySelector(".tomorrow").dataset.sky = tomorrowForecast?.weather ?? "none";
  updateText("", {
    version: tomorrowForecast
      ? tomorrowForecast.lead_days === 1 ? "Next-day forecast" : "Two-day outlook"
      : "Awaiting forecast",
    "local-time": clockFormatter.format(now),
    "date-label": validDay ? dayFormatter.format(new Date(picker.value + "T12:00:00Z")) : "Select date",
  });
  updateText("tomorrow-", {
    date: dateFormatter.format(new Date(tomorrowDate + "T12:00:00Z")),
    issue: formatTime(tomorrowForecast?.issue_time),
    cutoff: formatTime(tomorrowForecast?.observation_cutoff),
    updated: formatTime(tomorrowForecast?.published_at ?? manifest?.updated_at),
    status: joinStatus(
      tomorrowForecast?.kind === "backtest" && "Reconstructed forecast.",
      tomorrowForecast?.weather_grouped_from_legacy && grouped,
      tomorrowForecast?.lead_days === 2 && today.hour >= 20 && "Two-day outlook · Update pending",
      feedNote,
    ),
  });

  const recommended = manifest?.validation_selected;
  const code = chosenPair ?? (pairCodes.includes(recommended) ? recommended : "RR");
  const reference = code === "LL" ? "RR" : "LL";
  for (const input of modelInputs) {
    input.checked = input.value === code[input.name === "temperature" ? 0 : 1];
  }

  const forecasts = { tomorrow: tomorrowForecast, actual: { temperature_f: actual?.temp_f, weather: actual?.weather } };
  for (const [panel, combo] of [["baseline", reference], ["advanced", code]]) {
    const heading = getElement(panel + "-heading");
    if (heading.dataset.pair !== combo) {
      heading.dataset.pair = combo;
      if (combo === "LL" || combo === "RR") {
        heading.innerHTML = combo === "LL" ? icon("linear") + "Linear" : icon("forest") + "Random Forest";
      } else {
        heading.innerHTML = `<span>${icon("thermometer")}${combo[0] === "L" ? "Linear" : "Forest"}</span>
          <span>${icon("cloud")}${combo[1] === "L" ? "Logistic" : "Forest"}</span>`;
      }
      heading.setAttribute("aria-label",
        (combo[0] === "L" ? "Linear regression" : "Random forest") + " for temperature, " +
        (combo[1] === "L" ? "logistic regression" : "random forest") + " for weather");
    }
    const temperature = pair?.[combo[0] === "L" ? "baseline" : "advanced"];
    const weather = pair?.[combo[1] === "L" ? "baseline" : "advanced"];
    forecasts[panel] = {
      temperature_f: temperature?.temperature_f,
      weather: weather?.weather,
      probabilities: weather?.probabilities,
    };
  }

  for (const [panel, forecast] of Object.entries(forecasts)) {
    const hasWeather = Object.hasOwn(weatherNames, forecast?.weather);
    const sky = hasWeather ? forecast.weather : "none";
    const fallback = panel === "tomorrow" ? "Awaiting forecast" : "—";
    updateText(panel + "-", {
      temp: formatTemperature(forecast?.temperature_f, unit),
      weather: weatherNames[sky] ?? fallback,
    });
    getElement(panel + "-temp").parentElement.classList.toggle("empty", !isNumeric(forecast?.temperature_f));
    getElement(panel + "-sky").setAttribute("href", "./static/icons.svg#sky-" + sky);
    if (panel === "actual") continue;
    if (panel !== "tomorrow") {
      const diff = isNumeric(forecast?.temperature_f) && isNumeric(actual?.temp_f)
        ? forecast.temperature_f - actual.temp_f : null;
      const match = getElement(panel + "-match");
      const known = hasWeather && Object.hasOwn(weatherNames, actual?.weather);
      const matched = forecast.weather === actual?.weather;
      const result = matched ? "Weather match" : "Weather mismatch";
      match.className = known ? (matched ? "match" : "miss") : "";
      match.title = known ? result : "";
      match.innerHTML = known ? icon(matched ? "check" : "miss") + `<span class="sr-only">${result}</span>` : "";
      updateText(panel + "-", { delta: diff === null ? "" : formatTemperature(diff, unit, true) });
    }

    const probs = getElement(panel + "-probs");
    probs.hidden = !forecast?.probabilities;
    probs.innerHTML = Object.entries(weatherNames).map(([key, label]) => {
      const value = forecast?.probabilities?.[key];
      const percent = isNumeric(value) && value >= 0 && value <= 1 ? Math.round(value * 100) : null;
      return `<div class="prob ${key}" title="${label}">
        ${icon(key)}<span class="prob-label">${label}</span><b>${percent === null ? "—" : percent + "%"}</b>
        <span class="track"><i style="width:${percent ?? 0}%"></i></span>
      </div>`;
    }).join("");
  }

  const hasT = isNumeric(actual?.temp_f),
    hasW = Object.hasOwn(weatherNames, actual?.weather),
    hours = actual?.hours;
  let percent = null;
  if (isNumeric(hours)) {
    let expectedHours = actual.expected_hours;
    if (!expectedHours) {
      const midnight = Date.parse(picker.value + "T00:00:00Z");
      expectedHours = 0;
      for (let hour = 0; hour < 32; hour++) {
        if (stationClock(midnight + hour * 3600000).date === picker.value) expectedHours++;
      }
    }
    percent = (100 * hours) / expectedHours;
  }
  const incomplete = !hasT && !hasW ? "Observations" : !hasT ? "Temperature" : "Weather";
  const status = pending ? "Observations pending" : incomplete + " unavailable";
  updateText("actual-", {
    status: archiveNote || !validDay || (hasT && hasW) ? "" : status,
    hours: isNumeric(hours) ? hours + " h" : null,
  });
  updateText("", { "coverage-value": percent === null ? null : Math.round(percent) + "%" });
  getElement("coverage-bar").style.width = Math.min(100, percent ?? 0) + "%";
  document.querySelector(".coverage").hidden = percent === null;

  updateText("selected-", {
    kind: pair ? (backtest ? "Historical backtest" : "Published forecast") : "No forecast",
    issued: formatTime(pair?.issue_time),
    published: backtest ? "Reconstructed" : formatTime(pair?.published_at),
    cutoff: formatTime(pair?.observation_cutoff),
    "last-ob": formatTime(pair?.last_observation_utc),
  });
  updateText("", {
    "archive-status": archiveNote || joinStatus(
      !pair && (pending ? "Forecast pending" : "No forecast for this date"),
      pair?.weather_grouped_from_legacy && grouped,
    ),
  });
  getElement("prev-date").disabled = picker.disabled || !validDay || picker.value <= picker.min;
  getElement("next-date").disabled = picker.disabled || !validDay || picker.value >= picker.max;
}

async function loadDate() {
  const ticket = ++sequence,
    day = picker.value,
    month = day.slice(0, 7),
    cached = months.get(month);
  archiveNote = manifest ? "" : feedNote;
  selected = null;
  if (!manifest) return renderPage();
  if (!day || day < picker.min || day > picker.max) {
    archiveNote = "Choose an available date";
    return renderPage();
  }
  if (!manifest.months.includes(month)) {
    selected = manifest.forecasts.find((row) => row.target_date === day);
    return renderPage();
  }
  selected = cached?.days[day];
  if (cached && cached.revision === manifest.updated_at) return renderPage();
  const revision = manifest.updated_at;
  if (!cached) archiveNote = "Loading…";
  renderPage();
  try {
    const url = new URL("./data/" + month + ".json", document.baseURI);
    url.searchParams.set("v", version);
    if (revision) url.searchParams.set("rev", revision);
    const response = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(15000) });
    if (!response.ok) throw new Error(String(response.status));
    const { days } = await response.json();
    if (ticket !== sequence) return;
    if (!days || typeof days !== "object") throw new Error("Invalid archive");
    months.set(month, { days, revision });
    selected = days[day];
    archiveNote = "";
  } catch {
    if (ticket !== sequence) return;
    archiveNote = cached ? "Offline · Saved forecast" : "Archive unavailable · Retrying…";
  }
  renderPage();
}

async function refreshArchive() {
  if (refreshing) return;
  refreshing = true;
  try {
    const url = new URL("./data/index.json", document.baseURI);
    url.searchParams.set("v", version);
    const response = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(15000) });
    if (!response.ok) throw new Error(String(response.status));
    const next = await response.json();
    const classes = next.weather_classes;
    const expectedClasses = Object.keys(weatherNames);
    if (
      !Array.isArray(classes) ||
      classes.length !== expectedClasses.length ||
      !expectedClasses.every((key) => classes.includes(key))
    ) {
      months.clear();
      manifest = null;
      feedNote = "Updating archive…";
    } else {
      if (!next.start_date || !Array.isArray(next.months) || !Array.isArray(next.forecasts))
        throw new Error("Invalid manifest");
      manifest = next;
      feedNote = "";
    }
  } catch {
    feedNote = manifest ? "Offline · Saved forecast" : "Forecast unavailable · Retrying…";
  }
  picker.disabled = !manifest;
  if (manifest) {
    const today = stationClock(new Date()).date;
    picker.min = manifest.start_date;
    picker.max = shiftDate(today, 1);
    const day = picker.value || manifest.latest_complete_date || today;
    picker.value = day < picker.min ? picker.min : day > picker.max ? picker.max : day;
  }
  try {
    await loadDate();
  } finally {
    refreshing = false;
  }
}

function setUnit(next) {
  unit = next;
  slider.setAttribute("aria-checked", unit === "C");
  for (const el of document.querySelectorAll("[data-temperature-unit]"))
    el.textContent = "°" + unit;
  try {
    localStorage.setItem("weather-temperature-unit", unit);
  } catch {}
  if (manifest || feedNote) renderPage();
}

let startX, dragged = false;
slider.onpointerdown = (event) => {
  if (!event.isPrimary || event.button !== 0) return;
  startX = event.clientX;
  dragged = false;
  slider.setPointerCapture(event.pointerId);
};
slider.onpointerup = (event) => {
  if (!event.isPrimary || !slider.hasPointerCapture(event.pointerId)) return;
  const distance = event.clientX - startX;
  dragged = Math.abs(distance) >= 8;
  if (dragged) setUnit(distance > 0 ? "C" : "F");
};
slider.onclick = (event) => {
  if (!dragged || event.detail === 0) setUnit(unit === "F" ? "C" : "F");
};
slider.onkeydown = (event) => {
  if (event.key === "ArrowLeft") setUnit("F");
  if (event.key === "ArrowRight") setUnit("C");
};

picker.onchange = loadDate;
for (const input of modelInputs)
  input.onchange = () => {
    chosenPair = [...modelInputs].filter((radio) => radio.checked).map((radio) => radio.value).join("");
    renderPage();
  };

for (const menu of document.querySelectorAll("details")) {
  document.addEventListener("click", (event) => {
    if (!menu.contains(event.target)) menu.open = false;
  });
  menu.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      menu.open = false;
      menu.querySelector("summary").focus();
    }
  });
  menu.addEventListener("focusout", (event) => {
    if (event.relatedTarget && !menu.contains(event.relatedTarget)) menu.open = false;
  });
}
for (const [id, step] of [
  ["prev-date", -1],
  ["next-date", 1],
])
  getElement(id).onclick = () => {
    picker.value = shiftDate(picker.value, step);
    loadDate();
  };
try {
  if (localStorage.getItem("weather-temperature-unit") === "C") unit = "C";
} catch {}
setUnit(unit);
refreshArchive();
setInterval(refreshArchive, 60000);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refreshArchive();
});
