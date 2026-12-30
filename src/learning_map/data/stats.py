"""第二章（統計）：貝氏階層模型與因果推論的經典資料集。

都是小型表格，回傳 pandas DataFrame，第一次呼叫下載到 `data/<名稱>/`，之後讀快取。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..paths import data_dir
from ._download import download, kaggle_files

RADON_URL = "https://raw.githubusercontent.com/pymc-devs/pymc-examples/main/examples/data/radon.csv"
PROP99_URL = ("https://raw.githubusercontent.com/OscarEngelbrektson/SyntheticControlMethods/"
              "master/examples/datasets/smoking_data.csv")
DEHEJIA_URL = "https://users.nber.org/~rdehejia/data"


# ---------------------------------------------------------------- 貝氏


def load_radon() -> pd.DataFrame:
    """Radon：明尼蘇達州 85 個郡、919 戶住宅的室內氡氣測量（Gelman & Hill 2007）。

    階層模型、貝氏模型比較用（PyMC 官方範例同一份資料）。欄位：
    - `county`：郡名；`county_idx`：0–84 的郡編號，可以直接當模型裡的索引
    - `floor`：測量樓層，0 = 地下室、1 = 一樓（家戶層級的預測變數）
    - `log_radon`：log(氡氣濃度, pCi/L)，目標變數
    - `uranium`：該郡土壤的鈾含量（ppm）；`log_uranium`：取 log（郡層級的預測變數）

    各郡樣本數從 1 戶到 116 戶不等：樣本少的郡在「不合併」模型裡估計很不穩，
    正好看出階層模型部分合併（shrinkage）的效果。
    """
    path = download(RADON_URL, data_dir("radon") / "radon.csv")
    raw = pd.read_csv(path)
    df = pd.DataFrame({
        "county": raw["county"].astype(str).str.strip(),
        "county_idx": raw["county_code"].astype(int),
        "floor": raw["floor"].astype(int),
        "log_radon": raw["log_radon"].astype(float),
        "uranium": raw["Uppm"].astype(float),
    })
    df["log_uranium"] = np.log(df["uranium"])
    return df


# ---------------------------------------------------------------- 因果推論

LALONDE_INT_COLS = ["treat", "age", "education", "black", "hispanic", "married", "nodegree"]


def load_lalonde(controls: str = "psid") -> pd.DataFrame:
    """LaLonde（1986）／Dehejia & Wahba（1999）的 NSW 職訓計畫資料，傾向分數的經典教材。

    處理組固定是 NSW 隨機實驗裡參加職訓的 185 人（Dehejia–Wahba 子樣本），對照組可以選：
    - `"experimental"`：同一個實驗隨機分到對照組的 260 人 → 隨機實驗，
      兩組 re78 平均直接相減就是可信的 ATT（約 1,794 美元），拿來當「標準答案」
    - `"psid"`（預設）：PSID 調查的 2,490 人；`"cps"`：CPS 調查的 15,992 人
      → 觀察性資料，對照組比處理組有錢、年長、學歷高很多，直接相減會得到大幅負的偏誤估計，
      這正是配對、IPW、雙重穩健要修正的問題

    欄位：`treat`（1 = 參加職訓）、`age`、`education`（受教育年數）、`black`、`hispanic`、
    `married`、`nodegree`（沒有高中學歷）、`re74`、`re75`（處理前的年收入，美元）、
    `re78`（處理後的年收入，結果變數）。
    資料來源：Dehejia 在 NBER 的網頁（Stata 格式，pandas 可以直接讀）。
    """
    if controls not in ("experimental", "psid", "cps"):
        raise ValueError('controls 只能是 "experimental"、"psid" 或 "cps"')
    folder = data_dir("lalonde")

    def read(name: str) -> pd.DataFrame:
        path = download(f"{DEHEJIA_URL}/{name}.dta", folder / f"{name}.dta")
        return pd.read_stata(path)

    nsw = read("nsw_dw")
    if controls == "experimental":
        df = nsw
    else:
        df = pd.concat([nsw[nsw["treat"] == 1], read(f"{controls}_controls")], ignore_index=True)
    df = df.drop(columns=["data_id"], errors="ignore")
    df[LALONDE_INT_COLS] = df[LALONDE_INT_COLS].astype(int)
    df[["re74", "re75", "re78"]] = df[["re74", "re75", "re78"]].astype(float)
    return df.reset_index(drop=True)


def load_prop99() -> pd.DataFrame:
    """加州 Proposition 99 菸草稅（1988 年 11 月通過，1989 年起每包加稅 25 美分）。

    Abadie, Diamond & Hainmueller（2010）合成控制論文的原始資料；
    差異中的差異（DiD）與合成控制用。長格式 panel：39 州 × 1970–2000 年。
    欄位：
    - `state`、`year`
    - `cigsale`：每人香菸銷售量（包），結果變數
    - `retprice`：香菸零售價（美分）；`lnincome`：人均所得取 log；
      `beer`：人均啤酒消費；`age15to24`：15–24 歲人口比例（共變數，早期年份有缺值）
    - `treated`：加州 = 1；`post`：1989 年以後 = 1（另外加的方便欄位）

    38 個對照州在這段期間都沒有大幅調高菸稅（論文已經排除會干擾的州）。
    合成控制要寬格式：`df.pivot(index="year", columns="state", values="cigsale")`。
    """
    path = download(PROP99_URL, data_dir("prop99") / "smoking_data.csv")
    df = pd.read_csv(path)
    df["year"] = df["year"].astype(int)
    df["treated"] = (df["state"] == "California").astype(int)
    df["post"] = (df["year"] >= 1989).astype(int)
    return df.sort_values(["state", "year"]).reset_index(drop=True)


# ---------------------------------------------------------------- 多變量

GASOLINE_URL = "https://raw.githubusercontent.com/cran/pls/master/data/gasoline.RData"


def load_gasoline() -> tuple[pd.Series, pd.DataFrame]:
    """Gasoline（Kalivas 1997）：60 個汽油樣本的辛烷值與近紅外光譜（900–1700 nm，每 2 nm，401 個波長）。

    PLS 迴歸的經典資料（R `pls` 套件附的資料；Rdatasets 沒有收錄，所以直接下載 `.RData` 再用 `rdata` 解析）。
    回傳 `(octane, nir)`：`octane` 是長度 60 的 Series；`nir` 是 60 × 401 的 DataFrame，欄名是波長（整數，nm）。
    """
    import warnings

    import rdata

    path = download(GASOLINE_URL, data_dir("gasoline") / "gasoline.RData")
    class_map = dict(rdata.conversion.DEFAULT_CLASS_MAP)
    class_map["data.frame"] = lambda obj, attrs: obj  # 光譜是 data.frame 裡的矩陣欄（AsIs），pandas 轉不了，自己拆
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = rdata.conversion.convert(rdata.parser.parse_file(path), class_map)["gasoline"]
    nir = g["NIR"]
    wavelengths = [int(str(w).split()[0]) for w in nir.coords[nir.dims[1]].values]
    X = pd.DataFrame(np.asarray(nir, dtype=float), columns=wavelengths)
    X.columns.name = "wavelength_nm"
    octane = pd.Series(np.asarray(g["octane"], dtype=float), name="octane")
    return octane, X


# ---------------------------------------------------------------- 結構方程模型

DEMO_GROWTH_URL = "https://raw.githubusercontent.com/yrosseel/lavaan/master/data/Demo.growth.rda"


def load_demo_growth() -> pd.DataFrame:
    """Demo.growth（R `lavaan` 套件的範例資料）：400 人、4 個時間點的重複測量，潛在成長曲線用。

    欄位：`t1`–`t4` 是四次測量；`x1`、`x2` 是不隨時間變的共變量；`c1`–`c4` 是隨時間變的共變量。
    Rdatasets 沒有收錄 lavaan 的資料，所以直接下載 `.rda` 再用 `rdata` 解析。
    （Holzinger & Swineford、Political Democracy 用 `semopy.examples` 內建的版本即可。）
    """
    import warnings

    import rdata

    path = download(DEMO_GROWTH_URL, data_dir("lavaan") / "Demo.growth.rda")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = rdata.read_rda(path)["Demo.growth"]
    df.columns = [str(c) for c in df.columns]  # rdata 給的欄名是 numpy 字串，轉成一般 str
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- A/B 測試


def load_cookie_cats() -> pd.DataFrame:
    """Cookie Cats（Kaggle `yufengsui/mobile-games-ab-testing`）：手機遊戲的 A/B 測試，90,189 名玩家。

    把強制等待的關卡門檻從第 30 關（`gate_30`，控制組）移到第 40 關（`gate_40`）。
    欄位：`userid`、`version`（組別）、`sum_gamerounds`（安裝後 14 天玩的局數）、
    `retention_1`、`retention_7`（安裝後第 1、7 天是否回來玩，bool）。
    需要 Kaggle 帳號（kagglehub）；也可以手動下載 `cookie_cats.csv` 放到 `data/kaggle/mobile-games-ab-testing/`。
    """
    folder = kaggle_files("yufengsui/mobile-games-ab-testing", competition=False, required=["cookie_cats.csv"])
    return pd.read_csv(folder / "cookie_cats.csv")


# ---------------------------------------------------------------- 可靠度分析

RELIABILITY_URL = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/{name}.csv"
RELIABILITY_SETS = ("braking", "capacitor", "cracks", "genfan", "ifluid", "imotor", "turbine", "valveSeat")


def load_reliability(name: str) -> pd.DataFrame:
    """R `survival` 套件附的工業可靠度資料（多數來自 Nelson、Meeker & Escobar 的教科書）。

    `statsmodels` 的 `get_rdataset` 找不到這幾個（Rdatasets 把它們登錄成 "genfan (reliability)" 這種名字），
    所以直接下載 Rdatasets 的 CSV。可用的名稱：

    - `genfan`：70 台柴油發電機風扇的運轉時數（`hours`）與是否失效（`status`），重度設限
    - `imotor`：馬達絕緣在 4 個溫度下的失效時間（`temp`、`time`、`status`），加速壽命試驗
    - `ifluid`：絕緣油在 7 個電壓下的崩潰時間（`time`、`voltage`），加速壽命試驗
    - `capacitor`：電容器在不同溫度、電壓下的壽命
    - `valveSeat`：41 台柴油引擎的閥座更換紀錄（`id`、`time`、`status`），可修系統
    - `braking`、`cracks`、`turbine`：其他教科書範例
    """
    if name not in RELIABILITY_SETS:
        raise ValueError(f"沒有 {name}；可用的有 {RELIABILITY_SETS}")
    path = download(RELIABILITY_URL.format(name=name), data_dir("reliability") / f"{name}.csv")
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c == "rownames"])


ADDT_URL = "https://raw.githubusercontent.com/cran/ADDT/master/data/{name}.rda"
ADDT_SETS = ("AdhesiveBondB", "SealStrength")


def load_addt(name: str) -> pd.DataFrame:
    """加速破壞性衰變試驗（ADDT）的資料（R `ADDT` 套件）：每個樣本只能量一次強度（量測會破壞樣本）。

    欄位：`TempC`（溫度，°C）、`TimeH`（老化時數）、`Response`（強度）。
    - `AdhesiveBondB`：黏著劑的黏著強度（牛頓），3 個溫度、82 個樣本（Escobar, Meeker, Kugler & Kramer 2003）
    - `SealStrength`：密封強度，5 個溫度、210 個樣本
    """
    import warnings

    import rdata

    if name not in ADDT_SETS:
        raise ValueError(f"沒有 {name}；可用的有 {ADDT_SETS}")
    path = download(ADDT_URL.format(name=name), data_dir("addt") / f"{name}.rda")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = rdata.read_rda(path)[name]
    df.columns = [str(c) for c in df.columns]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- 量測系統分析

GAGE_RR_URL = "https://raw.githubusercontent.com/cran/SixSigma/master/data/ss.data.rr.rda"


def load_gage_rr() -> pd.DataFrame:
    """Gage R&R 研究（R `SixSigma` 套件的 `ss.data.rr`；Cano et al. 2012《Six Sigma with R》第 5 章）。

    交叉設計：3 個原型（`prototype`）× 3 位操作員（`operator`）× 每人每件量 3 次（`run`），共 27 筆；
    `time1`、`time2` 是兩個量測值。Rdatasets 沒有收錄，所以直接下載 `.rda` 再用 `rdata` 解析。
    """
    import warnings

    import rdata

    path = download(GAGE_RR_URL, data_dir("sixsigma") / "ss.data.rr.rda")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = rdata.read_rda(path)["ss.data.rr"]
    df.columns = [str(c) for c in df.columns]  # rdata 給的欄名是 numpy 字串，轉成一般 str
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- 縱貫資料（進階）

RDATASETS_CSV_URL = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/{package}/{name}.csv"


def load_rdatasets_csv(package: str, name: str) -> pd.DataFrame:
    """直接下載 Rdatasets 的 CSV。

    少數資料在 Rdatasets 的索引裡登錄成「名稱 (所屬資料集)」，例如 survival 套件的 `pbcseq (pbc)`，
    `statsmodels` 的 `get_rdataset` 找不到，就用這個。例：`load_rdatasets_csv("survival", "pbcseq")`。
    """
    path = download(RDATASETS_CSV_URL.format(package=package, name=name), data_dir("rdatasets", package) / f"{name}.csv")
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c == "rownames"])


FDA_URL = "https://raw.githubusercontent.com/cran/fda/master/data/{name}.rda"


def _read_fda(name: str) -> dict:
    import warnings

    import rdata

    path = download(FDA_URL.format(name=name), data_dir("fda") / f"{name}.rda")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rdata.read_rda(path)[name]


def load_growth() -> dict:
    """Berkeley 成長研究（R `fda` 套件的 `growth`；Tuddenham & Snyder 1954）：函數型資料分析用。

    回傳 dict：`age`（31 個量測年齡，1–18 歲，間隔不等）、`boys`（31 × 39）、`girls`（31 × 54），單位公分；
    每一欄是一個孩子的身高曲線。
    """
    g = _read_fda("growth")
    return {"age": np.asarray(g["age"], dtype=float), "boys": np.asarray(g["hgtm"], dtype=float), "girls": np.asarray(g["hgtf"], dtype=float)}


def load_canadian_weather() -> dict:
    """加拿大 35 個氣象站的每日平均氣溫與降雨（R `fda` 套件的 `CanadianWeather`；Ramsay & Silverman）。

    回傳 dict：`temp`、`precip` 是 365 × 35 的 DataFrame（列是一年中的第幾天，欄是氣象站）；
    `region`（Atlantic、Pacific、Continental、Arctic）與 `province` 是以氣象站為索引的 Series。
    """
    c = _read_fda("CanadianWeather")
    place = [str(p) for p in np.asarray(c["place"])]
    daily = np.asarray(c["dailyAv"], dtype=float)  # 365 × 35 × 3：氣溫、降雨、log10 降雨
    return {
        "temp": pd.DataFrame(daily[:, :, 0], columns=place),
        "precip": pd.DataFrame(daily[:, :, 1], columns=place),
        "region": pd.Series([str(r) for r in np.asarray(c["region"])], index=place, name="region"),
        "province": pd.Series([str(r) for r in np.asarray(c["province"])], index=place, name="province"),
    }
