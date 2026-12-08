# Champaign 明日氣溫與天氣預測

預測伊利諾州 Champaign 附近 Willard Airport（CMI／KCMI）的次日平均氣溫與乾日（dry）、雨日（rainy）、雪日（snowy）三類天氣。模型使用華氏（°F），英文網站可切換為攝氏（°C）。網站使用同一份 Flask 樣板，本機可啟動 Flask，GitHub Pages 則提供預先產生的頁面、圖表與預測紀錄。[預測網站](https://dylandutp.github.io/champaign-weather/) · [原始碼](https://github.com/Dylandutp/champaign-weather) · [網站發布紀錄](https://github.com/Dylandutp/champaign-weather/actions/workflows/pages.yml)

**使用日曆**選擇目標日期，可並排檢視 Baseline、Advanced 與機場實測。Baseline 以線性迴歸預測日均溫、邏輯斯迴歸預測天氣。Advanced 針對兩項任務分別使用隨機森林迴歸與分類。每組列出氣溫、乾／雨／雪三類機率、溫差與分類命中情形。兩組共用該目標日前一晚的觀測截止時間。歷史查詢自 2026-01-01 起，觀測不足的欄位會保留原因。**明日預測**獨立顯示 Champaign 當地的明日結果。當日晚間正式預報尚未發布時，可先查看前一晚針對同一日期發出的兩天期初估。日曆會標示歷史回測（Historical backtest）與當時實際發布的預報。

**溫度滑桿**首次開啟預設為 °F。切換至 °C 會同步更新明日預測、日曆中的預測與實測、兩者的差值，以及溫度時間序列和 MAE 比較圖。瀏覽器會記住上次選擇。溫度值按 `(°F − 32) × 5/9` 換算，例如 68 °F 等於 20 °C。溫差與誤差按 `Δ°F × 5/9` 換算，例如預測高出 9 °F，等於高出 5 °C。

## 安裝與開啟

以下指令使用 Windows PowerShell、Git 與 Python 3.10。macOS／Linux 建立相同的虛擬環境後，以 `source .venv/bin/activate` 啟用。

```powershell
git clone https://github.com/Dylandutp/champaign-weather.git
cd champaign-weather
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

若只想查看已發布的預測，可從 `weather-data` 分支還原網站資料。在剛複製的專案根目錄執行下列指令，再開啟 [本機網站](http://127.0.0.1:5000/)。

```powershell
git worktree add --detach tmp/published origin/weather-data
New-Item -ItemType Directory -Force output/predictions/web, output/figures | Out-Null
Copy-Item tmp/published/web/*.json output/predictions/web/
Copy-Item tmp/published/figures/*.png output/figures/
python app.py
```

## 從原始觀測訓練與測試

在已啟用的虛擬環境中依序執行。首次下載涵蓋約二十年的氣象觀測。NWS 歷史預報另按日期下載，已有同版本的 `evaluation.zip` 時，可以使用其中的 `input/processed/nws_daily.csv` 省略 NWS 下載步驟。

```powershell
python -m cmi_weather.data
python train.py
python -m cmi_weather.nws --workers 3
python test.py
python -m cmi_weather.target_experiment
python -m cmi_weather.publish --bootstrap
python app.py export
python app.py
```

| 指令 | 產物與用途 |
| --- | --- |
| `python -m cmi_weather.data` | 取得 IEM 例行與特殊觀測，在 `input/processed/` 建立特徵、每日實測、逐時氣溫與年度完整度表。已有年度原始檔時可加 `--cached` 離線重建。 |
| `python train.py` | 針對兩種預報天數各訓練並保留四個模型，在 `output/models/` 寫入模型與訓練資訊，在 `output/metrics/` 保存驗證結果。 |
| `python -m cmi_weather.nws --workers 3` | 擷取 2025-01-01 至 2026-11-29 的 NWS 預報，按 CMI 有效觀測時刻配對並計算日均溫。 |
| `python test.py` | 在固定的 2026 測試期保留兩組模型的逐日預測，輸出成對的 MAE、RMSE、macro-F1 與比較圖，另含 NWS、延續預測等參考結果。 |
| `python -m cmi_weather.target_experiment` | 對隔日氣溫比較直接預測與連續溫差預測，在 `output/metrics/` 保存逐年驗證、測試成績和逐日配對結果。 |
| `python -m cmi_weather.publish --bootstrap` | 用三類模型與當時可見的觀測重建舊版歷史回測，並保留各日期與預報天數已實際發布的紀錄。 |
| `python app.py export` | 匯出 `output/site/`，可由靜態伺服器提供網站。 |

需要檢查資料規則與網站行為時，執行 `python -m pytest -q -s tests`。安裝 Node.js 後可另執行 `node --test tests/weather-domain.test.mjs`。使用相同 Python 環境開啟 `notebooks/weather_analysis.ipynb`，可檢視產出的資料與分析。

## 資料、特徵與標籤

主要資料由 Iowa Environmental Mesonet（IEM）的 ASOS/METAR 封存提供，使用站號 CMI，觀測時間轉成 `America/Chicago` 的當地日期。每次預報的名義發布時間為當地 20:00，只使用截至 19:45 的當日觀測及前七個完整日的資料。輸入包含氣溫、相對濕度、露點、降水量、氣壓、風速、風向分量、雲況、有效小時數及目標日期的週期性季節特徵。[IEM ASOS 下載入口](https://mesonet.agron.iastate.edu/request/download.phtml)

- **溫度單位**沿用 IEM 原始氣溫 `tmpf` 和露點 `dwpf` 的華氏（°F）。資料前處理、訓練特徵、日均溫標籤、模型輸出與 NWS 配對皆使用華氏。評估輸出以 `mae_f` 和 `rmse_f` 記錄溫度誤差。
- **日均溫**使用每個有效小時一筆例行觀測計算日平均。有效溫度小時數須達當地日長的 75%，且四個六小時區間各有觀測。夏令時間轉換日按 23 或 25 小時計算。
- **天氣**按整個當地日的站點觀測判定。例行或特殊觀測出現雪時標為 `snowy`，只有雨或毛毛雨等液態降水紀錄時標為 `rainy`。同日先雨後雪也歸為雪日。只有雨量或無法辨認的降水現象時保留未知。
- **乾日（`dry`）**合併原來合格的晴日和陰日，代表觀測支持全天無降水。仍需至少 75% 的應有小時可判讀天氣，且當地 08:00 至 15:59 至少六個小時可判讀雲況，覆蓋不足時保留未知。若可判讀日間小時中至少一半出現 BKN／OVC（多雲／全陰），理由保留為 `dry_cloudy`，其餘為 `dry_clear`。雲況仍是模型輸入。
- **預測可用性**要求前七日中至少四日具合格均溫，且最新例行觀測距發布時間不超過四小時。氣溫與天氣實測各有獨立門檻，因此兩項測試的有效天數可能不同。

以 12 月 8 日晚間預測 12 月 9 日為例，模型同時讀取 12 月 8 日截至 19:45 的統計值、最新觀測，以及 12 月 1 日至 7 日各自的日統計。每個完整日都保留自己的氣溫平均、最低、最高、平均濕度、累積降水等欄位。例如 `temp_mean_lag1` 是 12 月 7 日的均溫，`temp_mean_lag7` 是 12 月 1 日的均溫。七日窗只用來計算有效天數，沒有另外建立七日移動平均特徵。

每個模型先以訓練資料的各欄中位數補缺值，並為訓練時出現過缺值的欄位加入缺值指標。線性迴歸與邏輯斯迴歸接著使用 `StandardScaler` 逐欄做 z-score 標準化。線性迴歸額外用 PCA 去除接近線性相依的方向。兩個隨機森林直接使用補值後的特徵。各驗證折獨立估計這些轉換參數，測試與上線推論沿用已訓練的參數。目標日均溫保持華氏。

以完整的 2025 年為例，8,760 個應有小時中有 8,472 個氣溫觀測，345 天可計算合格日均溫。天氣標籤共 332 天，分為乾日 205 天、雨日 95 天、雪日 32 天，另外 33 天無法判定。各年度數值可在 `input/processed/quality.csv` 查詢。

## 驗證設計與結果

使用 2006 至 2025 年的開發資料，依序以 2023、2024、2025 為驗證年，訓練集隨時間擴增。各折只使用首筆驗證預報發出之前已完成的標籤。迴歸比較線性迴歸與隨機森林，分類比較邏輯斯迴歸與隨機森林。兩組模型在相同時間切分及特徵上完成訓練，歷史比較保存雙方各自的輸出。獨立的明日預報欄沿用依驗證成績選模的規則。固定測試期為 2026-01-01 至 2026-11-29，共 333 個目標日。

| 隔日預報模型 | 有效溫度天數 | MAE（°F）↓ | RMSE（°F）↓ | 有效天氣天數 | Macro-F1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline · 線性迴歸／邏輯斯迴歸 | 321 | 3.718 | 5.200 | 306 | 0.589 |
| Advanced · 隨機森林迴歸／分類 | 321 | 3.768 | 5.268 | 306 | 0.585 |

專案的隔日氣溫標準是整個測試集的 MAE **小於 5.0 °F**（溫差約 2.78 °C）。321 個有效日中，基準組與進階組的 MAE 分別為 3.718 °F 與 3.768 °F，兩者均達標。下表列出 306 個天氣實測與兩組預測齊全的日期中，各類別判對的天數。Macro-F1 對三類各給相同權重。

| 實測類別 | 測試天數 | 邏輯斯迴歸命中天數 | 隨機森林命中天數 |
| --- | ---: | ---: | ---: |
| 乾日 | 189 | 107 | 134 |
| 雨日 | 97 | 65 | 64 |
| 雪日 | 20 | 17 | 8 |

隨機森林判對較多乾日，整體正確率為 67.3%。邏輯斯迴歸判對較多雪日，整體正確率為 61.8%，Macro-F1 略高。完整分類報告、混淆矩陣和雨雪 F2 見 `output/metrics/proposal_comparison.json`。

在同一組 321 個測試日，以相同觀測時刻計算均溫，隨機森林的隔日 MAE 為 3.768 °F，以最新完整日均溫延續預測為 7.002 °F，NWS 為 1.496 °F。NWS 基準採用 20:00 以前已發出的美國本土 5 公里 NDFD 格點預報，在 CMI 所在格點將三小時預報線性內插至實測時刻。站點的機場觀測與格點覆蓋的空間範圍不同。歷史 IEM 檔使用觀測時間近似可取得時間，遲報和日後修訂可能影響歷史重建。[NOAA NDFD 公開封存](https://registry.opendata.aws/noaa-ndfd/)

### 隔日氣溫的預測目標實驗

直接法學習明日的全日均溫。溫差法先以發布日截至 19:45 的平均氣溫作為參考，學習「明日全日均溫 − 參考溫度」的連續值，再把預測溫差加回參考溫度。例如參考為 48 °F、模型預測降溫 2.5 °F，對外預報即為 45.5 °F。兩種方法使用相同樣本、特徵與模型設定，在還原後的均溫上計算 MAE 和 RMSE。

| 隔日氣溫模型 | 2023–2025 逐年驗證 MAE 平均（直接／溫差），°F | 2026 測試 MAE（直接／溫差），°F |
| --- | ---: | ---: |
| 線性迴歸 | 3.681／3.681 | 3.718／3.718 |
| 隨機森林迴歸 | 3.445／3.625 | 3.768／3.928 |

線性迴歸的輸入已包含參考均溫，兩種寫法在這批資料上產生相同預測（至數值計算精度）。隨機森林在三個驗證年均以直接法取得較小誤差，因此正式模型採直接法。獨立列示的 2026 測試包含 321 個相同有效日。逐日還原值保存在 `output/metrics/temperature_target_predictions.csv`。

## 還原發布版模型與評估檔

每個發布版提供 `bundle.joblib`、`metadata.json` 和 `evaluation.zip`。後者含測試摘要、驗證結果、逐日預測、圖表、完整度表與 NWS 配對表，本版另納入完整的 `input/processed/features.csv` 和 `input/processed/actuals.csv` 供 GitHub Actions 初始化三類歷史回測。原始觀測不隨 Release 分發，可用 `python -m cmi_weather.data` 下載至 `input/raw/`。以下使用 GitHub CLI 下載專案鎖定的版本，驗證三個檔案的 SHA-256 後解壓縮。也可從發布頁取得相同檔案。[模型與評估下載](https://github.com/Dylandutp/champaign-weather/releases)

```powershell
$pin = Get-Content .github/model.json -Raw | ConvertFrom-Json
New-Item -ItemType Directory -Force output/models, tmp/release | Out-Null
gh release download $pin.tag --repo Dylandutp/champaign-weather --pattern bundle.joblib --pattern metadata.json --dir output/models
gh release download $pin.tag --repo Dylandutp/champaign-weather --pattern evaluation.zip --dir tmp/release
$hashes = @{
    'output/models/bundle.joblib' = $pin.sha256
    'output/models/metadata.json' = $pin.metadata_sha256
    'tmp/release/evaluation.zip' = $pin.evaluation_sha256
}
foreach ($artifact in $hashes.Keys) {
    $digest = (Get-FileHash $artifact -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($digest -ne $hashes[$artifact]) { throw "SHA-256 不符 $artifact" }
}
Expand-Archive -LiteralPath tmp/release/evaluation.zip -DestinationPath . -Force
```

還原網站資料與模型後，執行 `python -m cmi_weather.data --recent`、`python -m cmi_weather.publish`、`python app.py export` 即可更新預測與近期實測。若已還原本版完整處理表與同版本模型，可直接執行 `python test.py` 重算整段固定測試期。

## 專案結構與部署

```text
app.py                        Flask 入口與靜態匯出
train.py / test.py            訓練與固定測試期評估
cmi_weather/                  資料整理、模型、NWS 配對、預報保存
templates/ / static/          網站樣板、樣式與日曆互動
input/raw/                    IEM 原始觀測、NWS 站點預報快取
input/processed/              特徵、每日實測、逐時氣溫、完整度與 NWS 配對
output/models/                模型與訓練資訊
output/metrics/               驗證 CSV、test_summary.json
output/predictions/           test_predictions.csv、web/ 每月 JSON
output/figures/ / output/site/ 評估圖表與可部署網站
notebooks/ / tests/           資料分析與自動測試
scripts/deploy.py             GitHub 初次部署
.github/                      鎖定模型版本、測試、模型 Release 與 Pages 工作流程
```

**發布新版模型**時，維護者將模型、模型資訊與評估壓縮檔放在同一個 Git 提交，並在 `.github/model.json` 記錄版本 tag、該提交的完整 SHA（`assets_commit`）及三個檔案各自的 SHA-256。更新這份檔案並推送至 `main`，或從 Actions 手動啟動 `Release pinned model`，會從指定提交取出檔案並逐一驗證。工作流程建立或取得該版本的 Release，再向 GitHub 核對三個已發布附件的雜湊，全數一致後才呼叫 Pages 工作流程。[模型發布紀錄](https://github.com/Dylandutp/champaign-weather/actions/workflows/model-release.yml)

**首次部署至自己的儲存庫**也可由擁有者使用 CLI 管理。完成訓練、評估與日曆初始化，確認版本鎖定檔與本機發布產物一致，提交專案變更並登入 GitHub CLI。執行 `python scripts/deploy.py --repo Dylandutp/champaign-weather` 會推送程式碼至 `main`、初始化 `weather-data`、處理模型 Release、設定 Pages 並觸發網站發布。部署自己的複本時，將參數換成自己的帳號與儲存庫名稱，並確認 Git 的 `origin` 指向該儲存庫。

新版第一次發布時，GitHub Actions 使用 Release 中的完整特徵與每日實測，以三類模型重建舊分類的歷史回測。舊版已實際發出的預報保留原選擇與模型版本，原先選晴或陰的對應為乾日，選雨或雪的仍對應雨或雪。顯示的乾日機率是原晴、陰機率之和，因此既發結果可能與合併後最高機率的類別不同。

後續由 GitHub Actions 依 Champaign 當地時間每日 06:15、20:05、20:35 更新。工作流程會載入鎖定版本的模型、抓取近期觀測、補齊預測並更新近三個已結束日期的實測，然後部署靜態網站。排程可能延遲，可在網站查看發布時間，亦可從 Actions 手動執行 `Refresh Champaign forecasts`。[查看工作流程](https://github.com/Dylandutp/champaign-weather/actions/workflows/pages.yml)
