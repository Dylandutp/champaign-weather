export const weatherNames = { dry: "Dry", rainy: "Rainy", snowy: "Snowy" };
export const isNumeric = Number.isFinite;
export const comparisonDesign = "linear-forest-v1";
export const pairCodes = ["LL", "LR", "RL", "RR"];

const stationFormatter = (options) =>
  new Intl.DateTimeFormat("en-US", { timeZone: "America/Chicago", ...options });
const calendar = stationFormatter({
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  hourCycle: "h23",
});
export const dateFormatter = stationFormatter({ weekday: "long", month: "short", day: "numeric" });
export const dayFormatter = stationFormatter({ month: "short", day: "numeric", year: "numeric" });
export const clockFormatter = stationFormatter({ hour: "numeric", minute: "2-digit", timeZoneName: "short" });
const timeText = stationFormatter({
  year: "numeric",
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
  timeZoneName: "short",
});

export function stationClock(instant) {
  const { year, month, day, hour } = Object.fromEntries(
    calendar.formatToParts(instant).map((part) => [part.type, part.value]),
  );
  return { date: [year, month, day].join("-"), hour: Number(hour) };
}

export function shiftDate(iso, count) {
  const date = new Date(iso + "T12:00:00Z");
  date.setUTCDate(date.getUTCDate() + count);
  return date.toISOString().slice(0, 10);
}
export const formatTime = (value) =>
  value && isNumeric(new Date(value).getTime()) ? timeText.format(new Date(value)) : "—";

export function formatTemperature(f, unit, difference = false) {
  if (!isNumeric(f)) return "—";
  const converted = unit === "C" ? ((f - (difference ? 0 : 32)) * 5) / 9 : f;
  const rounded = Number(converted.toFixed(1));
  return (
    (difference && rounded > 0 ? "+" : "") + rounded.toFixed(1) + (difference ? " °" + unit : "")
  );
}
