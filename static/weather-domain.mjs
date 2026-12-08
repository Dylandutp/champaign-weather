export const weatherNames = {dry:"Dry", rainy:"Rainy", snowy:"Snowy"};
export function matchesWeatherClasses(classes) {
  const keys=Object.keys(weatherNames);
  return Array.isArray(classes) && classes.length===keys.length && keys.every(key=>classes.includes(key));
}
const zone = "America/Chicago";
const localParts = new Intl.DateTimeFormat("en-US", {
  timeZone:zone, year:"numeric", month:"2-digit", day:"2-digit", hour:"2-digit", hourCycle:"h23"
});
const timeDisplay = new Intl.DateTimeFormat("en-US", {
  timeZone:zone, year:"numeric", month:"short", day:"numeric",
  hour:"numeric", minute:"2-digit", timeZoneName:"short"
});
const dateDisplay = new Intl.DateTimeFormat("en-US", {
  timeZone:zone, weekday:"long", month:"long", day:"numeric", year:"numeric"
});

export function localNow(instant) {
  const fields = Object.fromEntries(localParts.formatToParts(instant).map(p=>[p.type,p.value]));
  return {date:fields.year+"-"+fields.month+"-"+fields.day, hour:Number(fields.hour)};
}

export function shiftDay(iso, count) {
  const date = new Date(iso+"T12:00:00Z");
  date.setUTCDate(date.getUTCDate()+count);
  return date.toISOString().slice(0,10);
}

export function displayDate(iso) { return dateDisplay.format(new Date(iso+"T12:00:00Z")); }
export function dailyHours(iso) {
  // Iterate unique UTC hours. A local calendar day can have 23, 24, or 25.
  const midnight=Date.parse(iso+"T00:00:00Z");
  let count=0;
  for(let h=0;h<32;h++) {
    if (localNow(new Date(midnight+h*3600000)).date===iso) count++;
  }
  return count;
}
export function displayTime(value) {
  const date = value ? new Date(value) : null;
  return date && Number.isFinite(date.getTime()) ? timeDisplay.format(date) : "—";
}
export function numeric(value) { return typeof value==="number" && Number.isFinite(value); }
export function displayTemperature(fahrenheit, unit, difference=false) {
  if (!numeric(fahrenheit)) return "—";
  const value=unit==="C" ? (fahrenheit-(difference?0:32))*5/9 : fahrenheit;
  const rounded=Number(value.toFixed(1));
  return (difference && rounded>0?"+":"")+rounded.toFixed(1)+(difference?" °"+unit:"");
}

export function displayErrorMetric(fahrenheit, unit, digits=2) {
  if (!numeric(fahrenheit)) return "—";
  const value=unit==="C" ? fahrenheit*5/9 : fahrenheit;
  return value.toFixed(digits)+" °"+unit;
}

export function temperatureGoal(target,unit) {
  if (target?.operator!=="<" || !numeric(target.threshold_f)) return null;
  const limit="< "+displayErrorMetric(target.threshold_f,"F",1);
  const statuses=target.met_by_family??{};
  const status=met=>typeof met==="boolean" ? (met?"Goal met":"Goal not met") : "Unavailable";
  return {
    limit:unit==="C" ? limit+" (≈ "+displayErrorMetric(target.threshold_f,"C")+")" : limit,
    baseline:status(statuses.baseline),
    advanced:status(statuses.advanced),
  };
}

function issuedBy(forecast,target,lead,instant) {
  const issue=Date.parse(forecast.issue_time);
  return forecast.lead_days===lead && Number.isFinite(issue) && issue<=instant.getTime() &&
    localNow(new Date(issue)).date===shiftDay(target,-lead) &&
    (forecast.kind!=="live" || (Number.isFinite(Date.parse(forecast.published_at)) && Date.parse(forecast.published_at)<=instant));
}

export function availableComparison(record, instant) {
  const comparison=record?.comparison;
  if (!comparison || !["live","backtest"].includes(comparison.kind)) return null;
  return issuedBy(comparison,record.target_date,1,instant) ? comparison : null;
}

export function availableForecast(record, instant, tomorrow=false) {
  if (!record) return null;
  const {date,hour}=localNow(instant);
  const target=record.target_date;
  if (tomorrow && target!==shiftDay(date,1)) return null;
  const leads=tomorrow ? (hour>=20?[1,2]:[2]) : [1];
  for (const lead of leads) {
    const eligible=(record.forecasts??[]).filter(f => issuedBy(f,target,lead,instant));
    eligible.sort((a,b)=>(Number(b.kind==="live")-Number(a.kind==="live")) ||
      Date.parse(b.published_at??b.issue_time)-Date.parse(a.published_at??a.issue_time));
    if (eligible.length) return eligible[0];
  }
  return null;
}

export function results(forecast,actual) {
  const diff=numeric(forecast?.temperature_f) && numeric(actual?.temp_f)
    ? forecast.temperature_f-actual.temp_f : null;
  const matched=Object.hasOwn(weatherNames, forecast?.weather) && Object.hasOwn(weatherNames, actual?.weather)
    ? forecast.weather===actual.weather : null;
  return {diff,matched};
}
