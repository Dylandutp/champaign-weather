import {availableForecast,dailyHours,displayDate,displayTemperature,displayTime,localNow,numeric,results,shiftDay,weatherNames} from "./weather-domain.mjs";

const get=id=>document.getElementById(id);
const put=(id,value)=>{get(id).textContent=value;};
const picker=get("pick-date");
const slider=get("unit-slider");
const temperatures=new Map();
let unit="F";
try { if (localStorage.getItem("cmi-temperature-unit")==="C") unit="C"; } catch {}

function showTemperature(id, value) {
  temperatures.set(id,value);
  put(id,displayTemperature(value,unit,id==="delta"));
}

function setUnit(next) {
  unit=next;
  slider.value=unit==="F"?"0":"1";
  slider.setAttribute("aria-valuetext",unit==="F"?"Fahrenheit":"Celsius");
  for (const label of document.querySelectorAll("[data-temperature-unit]")) label.textContent="°"+unit;
  for (const button of document.querySelectorAll("[data-unit-choice]")) {
    button.setAttribute("aria-pressed",String(button.dataset.unitChoice===unit));
  }
  for (const [id,value] of temperatures) put(id,displayTemperature(value,unit,id==="delta"));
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

function drawSelection(record,now,message="") {
  const day=picker.value;
  const pending=day>=localNow(now).date;
  const f=availableForecast(record,now);
  const a=pending?null:record?.actual;
  const hasT=numeric(a?.temp_f),hasW=Object.hasOwn(weatherNames,a?.weather);
  put("archive-status",message || (!f && day ? (pending?"The next-day forecast for this date has not arrived.":"No next-day forecast is available for this date."):""));
  put("selected-kind",f?(f.kind==="backtest"?"Historical backtest":"Next-day forecast"):"Awaiting forecast");
  showTemperature("selected-temp",f?.temperature_f);
  put("selected-weather",weather(f?.weather));
  paintProbabilities("selected-probs",f?.probabilities);
  put("selected-issued",displayTime(f?.issue_time));
  put("selected-published",f?.kind==="backtest"?"Historical backtest":displayTime(f?.published_at));
  put("selected-cutoff",displayTime(f?.observation_cutoff));
  put("selected-last-ob",displayTime(f?.last_observation_utc));
  put("selected-model",f?.model_version??"—");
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
  const {diff,matched}=results(f,a);
  showTemperature("delta",diff);
  put("match",matched===null?"—":matched?"Match":"Miss");
}

async function readJSON(path) {
  const response=await fetch("./data/"+path,{cache:"no-store",signal:AbortSignal.timeout(15000)});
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
      const data=await readJSON(month+".json");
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
