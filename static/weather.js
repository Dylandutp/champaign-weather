import {availableComparison,availableForecast,dailyHours,displayDate,displayErrorMetric,displayTemperature,displayTime,localNow,matchesWeatherClasses,numeric,results,shiftDay,temperatureGoal,weatherNames} from "./weather-domain.mjs?v=dry-rainy-snowy";

const get=id=>document.getElementById(id);
const put=(id,value)=>{get(id).textContent=value;};
const picker=get("pick-date");
const slider=get("unit-slider");
const temperatures=new Map();
const families=["baseline","advanced"];
const archiveVersion=Object.keys(weatherNames).join("-");
const groupedNote="This forecast retains its original prediction, with Sunny and Cloudy grouped as Dry and their probabilities added.";
let unit="F";
try { if (localStorage.getItem("cmi-temperature-unit")==="C") unit="C"; } catch {}

function showTemperature(id, value, difference=false) {
  temperatures.set(id,{value,difference});
  put(id,displayTemperature(value,unit,difference));
}

function setUnit(next) {
  unit=next;
  slider.value=unit==="F"?"0":"1";
  slider.setAttribute("aria-valuetext",unit==="F"?"Fahrenheit":"Celsius");
  for (const label of document.querySelectorAll("[data-temperature-unit]")) label.textContent="°"+unit;
  for (const button of document.querySelectorAll("[data-unit-choice]")) {
    button.setAttribute("aria-pressed",String(button.dataset.unitChoice===unit));
  }
  for (const [id,{value,difference}] of temperatures) put(id,displayTemperature(value,unit,difference));
  drawMetrics(manifest?.comparison_metrics);
  for (const link of document.querySelectorAll("[data-figure-f]")) {
    const url=unit==="C"?link.dataset.figureC:link.dataset.figureF;
    link.setAttribute("href",url);
    link.querySelector("img").setAttribute("src",url);
  }
  try { localStorage.setItem("cmi-temperature-unit",unit); } catch {}
}
const weather=value=>weatherNames[value]??"—";
const monthCache=new Map();
let manifest=null, requestSequence=0, refreshBusy=false;

function paintProbabilities(id,values) {
  const box=get(id);
  const rows=Object.entries(weatherNames).map(([code,name])=>{
    const row=document.createElement("div");
    row.className="prob-row";
    const label=document.createElement("span");
    label.textContent=name;
    const track=document.createElement("span");
    track.className="track";
    const fill=document.createElement("i");
    const probability=values?.[code];
    const percent=numeric(probability) && probability>=0 && probability<=1 ? Math.round(probability*100) : null;
    fill.style.width=(percent??0)+"%";
    track.append(fill);
    const value=document.createElement("b");
    value.textContent=percent===null?"—":percent+"%";
    row.append(label,track,value);
    return row;
  });
  box.replaceChildren(...rows);
}

function drawTomorrow(now,loadError=false) {
  const target=shiftDay(localNow(now).date,1);
  const record=manifest?.forecasts?.find(row=>row.target_date===target);
  const f=availableForecast(record,now,true);
  put("tomorrow-date",displayDate(target));
  put("version",f?(f.lead_days===1?"Next-day forecast":"Two-day outlook"):"Awaiting forecast");
  showTemperature("tomorrow-temp",f?.temperature_f);
  put("tomorrow-type",f?weather(f.weather):"Forecast unavailable");
  get("tomorrow-sky").dataset.sky=f?.weather??"none";
  paintProbabilities("tomorrow-probs",f?.probabilities);
  put("tomorrow-issue",displayTime(f?.issue_time));
  put("tomorrow-cutoff",displayTime(f?.observation_cutoff));
  put("tomorrow-model",f?.model_version??"—");
  put("tomorrow-updated",displayTime(f?.published_at??manifest?.updated_at));
  const notices=[];
  if (!f) notices.push("No forecast is available for this date.");
  if (f?.kind==="backtest") notices.push("Historical backtest using archived observations.");
  if (f?.weather_grouped_from_legacy) notices.push(groupedNote);
  if (f?.lead_days===2 && localNow(now).hour>=20) notices.push("Showing the two-day outlook until the next-day forecast arrives.");
  if (loadError) notices.push(manifest?"Showing the last available data while the connection is unavailable.":"Could not load the forecast data.");
  put("tomorrow-status",notices.join(" "));
}

const reasonText={
  insufficient_hourly_temperature:"too few temperature readings or a six-hour reporting block with no readings",
  unresolved_precipitation:"precipitation was recorded, but its type is unclear",
  insufficient_present_weather:"too few hours with usable weather reports",
  insufficient_daylight_sky:"fewer than six hours of usable daytime cloud observations",
  day_in_progress:"waiting for the full day of observations",
  insufficient_hours:"too few hours of observations",
  insufficient_temperature:"too few hours with temperature readings",
  insufficient_sky:"too few daytime cloud observations",
  unknown_precipitation:"precipitation type is unclear",
  insufficient_coverage:"insufficient observation coverage",
  missing:"observations are missing",
};
function describe(reason,fallback) {return reasonText[reason]??fallback;}

function drawMetrics(metrics) {
  get("model-scores").hidden=!metrics;
  if (!metrics) {
    put("evaluation-period","Held-out scores are unavailable.");
    return;
  }
  put("evaluation-period",metrics.start_date+" to "+metrics.end_date+" · "+
    metrics.temperature_days+" days with temperature observations · "+metrics.weather_days+" days with weather labels");
  const goal=temperatureGoal(metrics.proposal_temperature_target,unit);
  get("temperature-goal").hidden=!goal;
  put("temperature-goal-limit",goal?.limit??"");
  for (const family of families) {
    const scores=metrics[family];
    put(family+"-goal",goal?.[family]??"—");
    put(family+"-mae",displayErrorMetric(scores?.mae_f,unit));
    put(family+"-rmse",displayErrorMetric(scores?.rmse_f,unit));
    put(family+"-f1",numeric(scores?.macro_f1)?scores.macro_f1.toFixed(3):"—");
    put(family+"-accuracy",numeric(scores?.accuracy)?(scores.accuracy*100).toFixed(1)+"%":"—");
  }
}

function drawFamily(family,prediction,actual) {
  showTemperature(family+"-temp",prediction?.temperature_f);
  put(family+"-weather",weather(prediction?.weather));
  paintProbabilities(family+"-probs",prediction?.probabilities);
  const {diff,matched}=results(prediction,actual);
  showTemperature(family+"-delta",diff,true);
  put(family+"-match",matched===null?"—":matched?"Match":"Miss");
}

function drawSelection(record,now,message="") {
  const day=picker.value;
  const pending=day>=localNow(now).date;
  const comparison=availableComparison(record,now);
  const a=pending?null:record?.actual;
  const hasT=numeric(a?.temp_f),hasW=Object.hasOwn(weatherNames,a?.weather);
  const missing="No model comparison is available for this date.";
  const retrospective=comparison?.kind==="backtest";
  const note=retrospective?"Historical backtest using observations available at the forecast cutoff.":"";
  const messages=[message,comparison?note:(pending?"The next-day model comparison has not arrived.":missing),
    comparison?.weather_grouped_from_legacy?groupedNote:""];
  put("archive-status",messages.filter(Boolean).join(" "));
  put("selected-kind",comparison?(retrospective?"Historical backtest":"Published forecast"):"Unavailable");
  for (const family of families) drawFamily(family,comparison?.[family],a);
  put("selected-issued",displayTime(comparison?.issue_time));
  put("selected-published",retrospective?"Reconstructed after the issue date":displayTime(comparison?.published_at));
  put("selected-cutoff",displayTime(comparison?.observation_cutoff));
  put("selected-last-ob",displayTime(comparison?.last_observation_utc));
  put("selected-model",comparison?.model_version??"—");
  showTemperature("actual-temp",a?.temp_f);
  put("actual-weather",weather(a?.weather));
  put("actual-hours",numeric(a?.hours)?a.hours+(a.hours===1?" hour":" hours"):"—");
  const coverage=day && numeric(a?.hours)?a.hours/(a.expected_hours||dailyHours(day)):null;
  put("coverage-value",coverage===null?"—":Math.round(coverage*100)+"%");
  get("coverage-bar").style.width=(coverage===null?0:Math.min(100,coverage*100))+"%";
  put("obs-tag",pending?"Pending":(hasT&&hasW?"Complete":hasT||hasW?"Partial":"Unavailable"));
  const notes=[];
  if(pending) notes.push("Observations will be available after the day ends.");
  else if (!a) notes.push("No observations are available for this date.");
  else {
    if (!hasT) notes.push("Temperature unavailable — "+describe(a.temp_reason,"too few hours of usable data"));
    if (!hasW) notes.push("Weather unavailable — "+describe(a.weather_reason,"the observations do not support a classification"));
  }
  put("actual-status",notes.join(" · "));
}

async function readJSON(path,revision) {
  const url=new URL("./data/"+path,document.baseURI);
  url.searchParams.set("v",archiveVersion);
  if (revision) url.searchParams.set("rev",revision);
  const response=await fetch(url,{cache:"no-store",signal:AbortSignal.timeout(15000)});
  if (!response.ok) throw new Error(String(response.status));
  return response.json();
}

function updateButtons() {
  get("prev-date").disabled=picker.disabled || picker.value<=picker.min;
  get("next-date").disabled=picker.disabled || picker.value>=picker.max;
}

async function showSelection(now=new Date()) {
  const seq=++requestSequence;
  updateButtons();
  const day=picker.value;
  if (!day || !manifest || day<picker.min || day>picker.max) {
    drawSelection(null,now,"Choose a date within the available range.");
    return;
  }
  const month=day.slice(0,7);
  if (!manifest.months?.includes(month)) {
    drawSelection(manifest.forecasts?.find(row=>row.target_date===day),now);
    return;
  }
  const cached=monthCache.get(month);
  if (!cached || cached.revision!==manifest.updated_at) {
    const revision=manifest.updated_at;
    if (!cached) drawSelection(null,now,"Loading the monthly archive…");
    try {
      const data=await readJSON(month+".json",revision);
      if (seq!==requestSequence) return;
      if (!data.days || typeof data.days!=="object") throw new Error("Invalid archive");
      monthCache.set(month,{data,revision});
    } catch {
      if (seq===requestSequence) drawSelection(cached?.data.days?.[day],now,
        cached?"Showing the saved record while the archive is unavailable.":"Could not load this month’s records. The page will retry automatically.");
      return;
    }
  }
  if (seq===requestSequence) drawSelection(monthCache.get(month).data.days?.[day],now);
}

async function refresh() {
  if (refreshBusy) return;
  refreshBusy=true;
  let now=new Date();
  put("local-time",displayTime(now));
  try {
    const next=await readJSON("index.json");
    if (!matchesWeatherClasses(next.weather_classes)) {
      const message="Waiting for the dry, rainy and snowy archive to update. The page will retry automatically.";
      picker.disabled=true;
      manifest=null;
      monthCache.clear();
      ++requestSequence;
      drawTomorrow(now);
      put("tomorrow-status",message);
      drawSelection(null,now,message);
      drawMetrics(null);
      updateButtons();
      return;
    }
    if (!next.start_date || !Array.isArray(next.months) || !Array.isArray(next.forecasts)) throw new Error("Invalid manifest");
    manifest=next;
    now=new Date();
    picker.min=manifest.start_date;
    picker.max=shiftDay(localNow(now).date,1);
    if (!picker.value) picker.value=manifest.latest_complete_date??localNow(now).date;
    if (picker.value>picker.max) picker.value=picker.max;
    if (picker.value<picker.min) picker.value=picker.min;
    picker.disabled=false;
    drawTomorrow(now);
    drawMetrics(manifest.comparison_metrics);
    await showSelection(now);
  } catch {
    drawTomorrow(now,true);
    if (manifest) {
      picker.max=shiftDay(localNow(now).date,1);
      await showSelection(now);
    } else {
      drawSelection(null,now,"Forecast data is unavailable. The page will retry automatically.");
      updateButtons();
    }
  } finally {
    refreshBusy=false;
  }
}
slider.addEventListener("input",()=>setUnit(slider.value==="0"?"F":"C"));
for (const button of document.querySelectorAll("[data-unit-choice]")) {
  button.addEventListener("click",()=>setUnit(button.dataset.unitChoice));
}
setUnit(unit);
picker.addEventListener("change",()=>showSelection());
for (const [id,step] of [["prev-date",-1],["next-date",1]]) {
  get(id).addEventListener("click",()=>{
    picker.value=shiftDay(picker.value,step);
    showSelection();
  });
}
refresh();
setInterval(refresh,60000);
document.addEventListener("visibilitychange",()=>{if(!document.hidden) refresh();});
