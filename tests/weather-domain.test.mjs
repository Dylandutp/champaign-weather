import test from "node:test";
import assert from "node:assert/strict";
import {availableComparison,availableForecast,dailyHours,displayErrorMetric,displayTemperature,localNow,matchesWeatherClasses,shiftDay,results,temperatureGoal,weatherNames} from "../static/weather-domain.mjs";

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
  assert.equal(displayErrorMetric(9,"C"),"5.00 °C");
  assert.equal(displayErrorMetric(null,"F"),"—");
});

test("historical comparisons preserve both families and the operational release separately",()=>{
  const baseline={temperature_f:33,weather:"rainy"}, advanced={temperature_f:40,weather:"dry"};
  const comparison={...official,baseline,advanced};
  const entry={...record,comparison};
  const before=new Date("2026-12-09T02:08:00Z"), after=new Date("2026-12-09T02:10:00Z");
  assert.equal(availableComparison(record,after),null);
  assert.equal(availableComparison(entry,before),null);
  assert.equal(availableComparison(entry,after),comparison);
  assert.equal(availableForecast(entry,after,true),official);
  const truth={temp_f:38,weather:"dry"};
  assert.deepEqual(results(comparison.baseline,truth),{diff:-5,matched:false});
  assert.deepEqual(results(comparison.advanced,truth),{diff:2,matched:true});
  assert.equal(availableComparison({...record,comparison:{...comparison,lead_days:2}},after),null);
  const retrospective={...comparison,kind:"backtest",published_at:null};
  assert.equal(availableComparison({...record,comparison:retrospective},after),retrospective);
});

test("the calendar and tomorrow use the three-category archive",()=>{
  assert.deepEqual(weatherNames,{dry:"Dry",rainy:"Rainy",snowy:"Snowy"});
  assert.equal(matchesWeatherClasses(["dry","rainy","snowy"]),true);
  assert.equal(matchesWeatherClasses(["sunny","cloudy","rainy","snowy"]),false);
  assert.equal(matchesWeatherClasses(undefined),false);
  assert.deepEqual(results({weather:"dry"},{weather:"dry"}),{diff:null,matched:true});
  assert.deepEqual(results({weather:"rainy"},{weather:"sunny"}),{diff:null,matched:null});
});

test("held-out MAE goal uses interval units and each family's published decision",()=>{
  const target={threshold_f:5,operator:"<",met_by_family:{baseline:true,advanced:true}};
  assert.deepEqual(temperatureGoal(target,"F"),{limit:"< 5.0 °F",baseline:"Goal met",advanced:"Goal met"});
  assert.deepEqual(temperatureGoal(target,"C"),
    {limit:"< 5.0 °F (≈ 2.78 °C)",baseline:"Goal met",advanced:"Goal met"});
  const older={threshold_f:3,operator:"<",met_by_family:{baseline:false}};
  assert.deepEqual(temperatureGoal(older,"F"),{limit:"< 3.0 °F",baseline:"Goal not met",advanced:"Unavailable"});
  assert.equal(temperatureGoal({percent:3,status:"undefined_denominator"},"F"),null);
});
