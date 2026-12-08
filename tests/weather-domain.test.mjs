import test from "node:test";
import assert from "node:assert/strict";
import {availableForecast,dailyHours,displayTemperature,localNow,shiftDay,results} from "../static/weather-domain.mjs";

const preliminary={lead_days:2,kind:"live",issue_time:"2026-12-08T02:00:00Z",published_at:"2026-12-08T02:06:00Z"};
const official={lead_days:1,kind:"live",issue_time:"2026-12-09T02:00:00Z",published_at:"2026-12-09T02:09:00Z"};
const record={target_date:"2026-12-09",forecasts:[preliminary,official]};
test("Chicago date uses station time across local midnight, leap day and DST",()=>{
  assert.deepEqual(localNow(new Date("2026-12-09T01:59:00Z")),{date:"2026-12-08",hour:19});
  assert.deepEqual(localNow(new Date("2026-03-08T08:02:00Z")),{date:"2026-03-08",hour:3});
  assert.equal(shiftDay("2024-02-28",1),"2024-02-29");
  assert.equal(dailyHours("2026-03-08"),23);
  assert.equal(dailyHours("2026-11-01"),25);
});
test("preliminary survives a delayed official release; no stale forecast after midnight",()=>{
  assert.equal(availableForecast(record,new Date("2026-12-09T01:59:00Z"),true),preliminary);
  assert.equal(availableForecast(record,new Date("2026-12-09T02:06:00Z"),true),preliminary);
  assert.equal(availableForecast(record,new Date("2026-12-09T02:09:00Z"),true),official);
  assert.equal(availableForecast(record,new Date("2026-12-09T06:00:00Z"),true),null);
});
test("calendar compares the previous evening's lead-one forecast and preserves partial truth",()=>{
  assert.equal(availableForecast(record,new Date("2026-12-09T01:59:00Z")),null);
  assert.equal(availableForecast(record,new Date("2026-12-10T12:00:00Z")),official);
  assert.deepEqual(results({temperature_f:41,weather:"rainy"},{temp_f:32,weather:null}),{diff:9,matched:null});
  assert.deepEqual(results({temperature_f:41,weather:"rainy"},{temp_f:null,weather:"snowy"}),{diff:null,matched:false});
});
test("unit switching uses the freezing-point offset only for absolute temperatures",()=>{
  assert.equal(displayTemperature(32,"F"),"32.0");
  assert.equal(displayTemperature(32,"C"),"0.0");
  assert.equal(displayTemperature(0,"C"),"-17.8");
  assert.equal(displayTemperature(-40,"C"),"-40.0");
  assert.equal(displayTemperature(9,"C",true),"+5.0 °C");
  assert.equal(displayTemperature(-9,"F",true),"-9.0 °F");
  assert.equal(displayTemperature(null,"C"),"—");
});
