import {availableForecast,dailyHours,displayDate,displayTime,localNow,numeric,results,shiftDay,weatherNames} from "./weather-domain.mjs";

const get=id=>document.getElementById(id);
const put=(id,value)=>{get(id).textContent=value;};
const picker=get("pick-date");
const temp=value=>numeric(value)?value.toFixed(1):"—";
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
  put("version",f?(f.lead_days===1?"隔日正式版":"提前兩日初估"):"等待預報");
  put("tomorrow-temp",temp(f?.temperature_c));
  put("tomorrow-type",f?weather(f.weather):"尚無可用預報");
  get("tomorrow-sky").dataset.sky=f?.weather??"none";
  paintProbabilities("tomorrow-probs",f?.probabilities);
  put("tomorrow-issue",displayTime(f?.issue_time));
  put("tomorrow-cutoff",displayTime(f?.observation_cutoff));
  put("tomorrow-model",f?.model_version??"—");
  put("tomorrow-updated",displayTime(f?.published_at??manifest?.updated_at));
  const notices=[];
  if (!f) notices.push("尚未收到此目標日期的預報。");
  if (f?.kind==="backtest") notices.push("這筆預測由歷史觀測重建。");
  if (f?.lead_days===2 && localNow(now).hour>=20) notices.push("晚間正式版更新中，暫顯示同日初估。");
  if (loadError) notices.push(manifest?"連線中斷，保留上次取得的資料。":"無法連線至資料檔。");
  put("tomorrow-status",notices.join(" "));
}

const reasonText={
  insufficient_hourly_temperature:"有效氣溫小時數或時段涵蓋不足",
  unresolved_precipitation:"有降水紀錄，但無法判定雨雪型態",
  insufficient_present_weather:"有效天氣現象觀測時數不足", insufficient_daylight_sky:"日間有效雲況少於六小時",
  day_in_progress:"等待全天觀測",
  insufficient_hours:"有效觀測時數不足", insufficient_temperature:"有效氣溫時數不足",
  insufficient_sky:"日間雲況觀測不足", unknown_precipitation:"降水型態無法判定",
  insufficient_coverage:"觀測涵蓋不足", missing:"缺少觀測",
};
function describe(reason,fallback) {return reasonText[reason]??reason??fallback;}

function drawSelection(record,now,message="") {
  const day=picker.value;
  const pending=day>=localNow(now).date;
  const f=availableForecast(record,now);
  const a=pending?null:record?.actual;
  const hasT=numeric(a?.temp_c),hasW=Object.hasOwn(weatherNames,a?.weather);
  put("archive-status",message || (!f && day ? (pending?"此日期的隔日正式預報尚未入庫。":"此日期沒有可用的隔日正式預報。"):""));
  put("selected-kind",f?(f.kind==="backtest"?"歷史回測":"已發布"):"等待預報");
  put("selected-temp",temp(f?.temperature_c));
  put("selected-weather",weather(f?.weather));
  paintProbabilities("selected-probs",f?.probabilities);
  put("selected-issued",displayTime(f?.issue_time));
  put("selected-published",f?.kind==="backtest"?"歷史重建":displayTime(f?.published_at));
  put("selected-cutoff",displayTime(f?.observation_cutoff));
  put("selected-last-ob",displayTime(f?.last_observation_utc));
  put("selected-model",f?.model_version??"—");
  put("actual-temp",temp(a?.temp_c));
  put("actual-weather",weather(a?.weather));
  put("actual-hours",numeric(a?.hours)?String(a.hours)+" 小時":"—");
  const coverage=day && numeric(a?.hours)?a.hours/(a.expected_hours||dailyHours(day)):null;
  put("coverage-value",coverage===null?"—":Math.round(coverage*100)+"%");
  get("coverage-bar").style.width=(coverage===null?0:Math.min(100,coverage*100))+"%";
  put("obs-tag",pending?"觀測中":(hasT&&hasW?"資料完整":hasT||hasW?"部分資料":"尚無資料"));
  const notes=[];
  if(pending) notes.push("等待全天觀測");
  else if (!a) notes.push("尚未取得此日期的有效實測。");
  else {
    if (!hasT) notes.push("氣溫："+describe(a.temp_reason,"有效小時不足"));
    if (!hasW) notes.push("天氣："+describe(a.weather_reason,"觀測無法可靠分類"));
  }
  put("actual-status",notes.join(" · "));
  const {diff,matched}=results(f,a);
  const rounded=diff===null?null:Number(diff.toFixed(1));
  put("delta",rounded===null?"—":(rounded>0?"+":"")+rounded.toFixed(1)+" °C");
  put("match",matched===null?"—":matched?"命中":"未命中");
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
    drawSelection(null,now,"請選擇可查詢範圍內的日期。");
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
    if (!cached) drawSelection(null,now,"讀取當月資料中…");
    try {
      const data=await readJSON(month+".json");
      if (seq!==requestSequence) return;
      if (!data.days || typeof data.days!=="object") throw new Error("Invalid archive");
      monthCache.set(month,{data,revision});
    } catch {
      if (seq===requestSequence) drawSelection(cached?.data.days?.[day],now,
        cached?"資料更新失敗，顯示快取紀錄。":"無法讀取此月份的紀錄，稍後將自動重試。");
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
      drawSelection(null,now,"預報資料尚未載入，請稍後再試。");
      updateButtons();
    }
  } finally {
    refreshBusy=false;
  }
}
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
