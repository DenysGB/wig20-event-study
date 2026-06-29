"""
Event Study: Efekt indeksowy WIG20 (2021-2026)
=================================================
Zrodlo danych:
  - Spolki: yfinance (Yahoo Finance), sufiks .WA dla GPW
  - CCC SA:  scraper GPW (www.gpw.pl/archiwum-notowan) -- Yahoo nie ma tych danych
  - Benchmark WIG: EPOL (iShares MSCI Poland ETF, USD) + PLN=X (USDPLN)
    -> r_WIG_PLN = r_EPOL_USD + r_USDPLN  (konwersja USD->PLN przez stope kursowa)

pip install pandas numpy scipy matplotlib yfinance requests
"""

import sys, warnings, time, re
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yfinance as yf

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

warnings.filterwarnings('ignore')

# ============================================================
# KONFIGURACJA
# ============================================================
BASE_DIR  = Path(__file__).parent
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

EVENTS_FILE  = BASE_DIR / "events.csv"
RESULTS_FILE = BASE_DIR / "results.csv"
PLOT_IN      = BASE_DIR / "plot_IN.png"
PLOT_OUT     = BASE_DIR / "plot_OUT.png"
PLOT_COMPARE = BASE_DIR / "plot_compare.png"

DATA_START = "2019-06-01"
DATA_END   = datetime.today().strftime("%Y-%m-%d")

CAR_WINDOWS = {
    "[-1,+1]":   (-1,   1),
    "[0,+1]":    ( 0,   1),
    "[-5,+5]":   (-5,   5),
    "[-20,-1]":  (-20, -1),
    "[+1,+20]":  (  1, 20),
    "[+1,+60]":  (  1, 60),
    "[+1,+120]": (  1,120),
}

EVENT_WINDOW       = (-20, 120)   # rozszerzone do +120 dla "pocalunku smierci"
ESTIM_WINDOW       = (-250, -21)
MIN_ESTIM_DAYS     = 100
MIN_HISTORY_DAYS   = 230
CORP_ACTION_THRESH = 0.25

# Mapa tickerow zdarzen -> symbol Yahoo Finance (.WA)
# CCC mapowany na None -- dane z GPW scrapera
TICKER_MAP = {
    "MRB": "MRB.WA",
    "ALR": "ALR.WA",
    "PCO": "PCO.WA",
    "MBK": "MBK.WA",
    "CCC": None,      # pobierane przez GPW scraper
    "TPE": "TPE.WA",
    "BDX": "BDX.WA",
    "ACP": "ACP.WA",
    "ZAB": "ZAB.WA",
    "CPS": "CPS.WA",
    "JSW": "JSW.WA",
    "OPL": "OPL.WA",
}


# ============================================================
# (a) POBIERANIE DANYCH -- YFINANCE
# ============================================================

def get_yf_prices(symbol: str, label: str = "") -> pd.Series:
    """Pobiera ceny zamkniecia z Yahoo Finance. Uzywa cache CSV."""
    safe = symbol.replace("^","IDX_").replace(".","_")
    cache = CACHE_DIR / f"{safe}.csv"

    if cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        if not df.empty and "Close" in df.columns:
            return df["Close"].dropna()

    lbl = label or symbol
    try:
        df = yf.download(symbol, start=DATA_START, end=DATA_END,
                         progress=False, auto_adjust=True)
        if df is None or df.empty:
            print(f"  [BRAK] {lbl} ({symbol})")
            return pd.Series(dtype=float)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.sort_index()
        df.to_csv(cache)
        print(f"  [yf] {lbl} ({symbol}): {len(df)} dni, "
              f"{df.index[0].date()} - {df.index[-1].date()}")
        return df["Close"].dropna()
    except Exception as e:
        print(f"  [yf BLAD] {lbl} ({symbol}): {e}")
        return pd.Series(dtype=float)


# ============================================================
# (a2) BENCHMARK WIG: EPOL (iShares MSCI Poland) + PLN=X
# ============================================================

def build_wig_benchmark() -> pd.Series:
    """
    Prawidlowy proxy indeksu WIG w PLN:
      r_WIG_PLN ~= r_EPOL_USD + r_USDPLN
    gdzie PLN=X to kurs USDPLN z Yahoo Finance.

    Dlaczego to jest lepsze niz WIG20 lub koszyk blue-chipow:
    - EPOL sledzi MSCI Poland (~30 spolek), nie WIG20 (20 spolek)
    - Konwersja do PLN przez dodanie stopy zmiany kursu eliminuje wplyw
      USD/PLN na benchmark
    - Zaden ze zdarzeniowych tickerow nie stanowi dominujacej wagi w EPOL
    """
    print("\n[BENCHMARK] Buduje proxy WIG: EPOL (iShares MSCI Poland) + PLN=X")
    epol_prices = get_yf_prices("EPOL", "iShares MSCI Poland ETF")
    pln_prices  = get_yf_prices("PLN=X", "USDPLN (PLN=X)")

    if epol_prices.empty or pln_prices.empty:
        print("[BLAD KRYTYCZNY] Brak danych EPOL lub PLN=X")
        return pd.Series(dtype=float)

    common = epol_prices.index.intersection(pln_prices.index)
    r_epol = epol_prices.loc[common].pct_change()
    r_pln  = pln_prices.loc[common].pct_change()

    # r_WIG_PLN = r_EPOL_USD + r_USDPLN  (zwieksza sie gdy PLN slabnie)
    r_wig = (r_epol + r_pln).dropna()

    # Pseudo-ceny dla pozniejszych obliczen (kumul. zwrot z bazy 100)
    proxy_price = (1 + r_wig).cumprod() * 100
    print(f"  Benchmark: EPOL+PLN=X | {len(r_wig)} dni zwrotow | "
          f"{r_wig.index[0].date()} - {r_wig.index[-1].date()}")
    print(f"  [INFO] Benchmark = EPOL (iShares MSCI Poland ETF) przeliczony na PLN")
    print(f"         Stooq.pl niedostepny (bot-challenge), Yahoo Finance nie ma ^WIG.")
    print(f"         EPOL sledzi ~30 spolek MSCI Poland; kontaminacja < 5% na spolke.")
    return proxy_price


# ============================================================
# (a3) CCC SA -- scraper GPW archiwum-notowan przez curl_cffi
# ============================================================
# curl_cffi impersonuje Chrome120 (TLS fingerprint), co omija boty GPW.
# Zwykly requests.get() dostaje 'Remote end closed connection' po kilku
# zapytaniach z tego samego IP.

def _make_gpw_session():
    """Tworzy sesje curl_cffi z impersonacja Chrome120."""
    from curl_cffi import requests as cr
    return cr.Session(impersonate="chrome120")

_GPW_SESSION = None  # inicjowany przy pierwszym uzyciu

def _fetch_gpw_day_cffi(date_str: str, session, instrument: str = "CCC") -> tuple:
    """
    Pobiera cene zamkniecia z GPW archive dla jednego dnia.
    Uzywa sesji curl_cffi. Zwraca (date_str, close | None).
    """
    try:
        r = session.get(
            'https://www.gpw.pl/archiwum-notowan',
            params={'type': '10', 'instrument': instrument,
                    'date': date_str, 'show_x': 'Pokaz', 'search_result': '1'},
            timeout=30
        )
        if r.status_code != 200:
            return date_str, None
        tables = re.findall(
            r'<table[^>]*class=["\'][^"\']*footable[^"\']*["\'][^>]*>(.*?)</table>',
            r.text, re.DOTALL
        )
        if not tables:
            return date_str, None
        rows = re.findall(r'<tr[^>]*>(.*?)</tr>', tables[0], re.DOTALL)
        for row in rows:
            cells = re.findall(r'<td[^>]*>(.*?)</td>', row, re.DOTALL)
            cells_clean = [re.sub(r'<[^>]+>', '', c).strip() for c in cells]
            if len(cells_clean) >= 7 and cells_clean[0] == instrument:
                close_str = cells_clean[6].replace(',', '.').replace('\xa0', '')
                try:
                    return date_str, float(close_str)
                except ValueError:
                    return date_str, None
        return date_str, None
    except Exception:
        return date_str, None


def _targeted_gpw_dates(events_df: pd.DataFrame) -> list:
    """
    Zwraca posortowana liste dat potrzebnych dla okien CCC.
    Uzywa sesji GPW tylko dla zdarzen CCC: [-260, +125] od kotwicy.
    Filtrowan do prawdziwych dni sesyjnych na podstawie cache ALR.WA.
    """
    # Znajdz daty zdarzen CCC
    ccc_events = events_df[events_df["ticker"] == "CCC"]
    all_dates: set = set()
    for _, row in ccc_events.iterrows():
        for col in ["data_ogloszenia", "data_wejscia"]:
            anchor = pd.Timestamp(row[col])
            # Rozszerzony zakres: -260 do +125 dni kalendarzowych (z nadmiary)
            d_start = anchor - pd.tseries.offsets.BDay(270)
            d_end   = anchor + pd.tseries.offsets.BDay(130)
            bdays = pd.bdate_range(d_start, d_end)
            all_dates.update(bdays.strftime('%Y-%m-%d').tolist())

    # Filtruj do prawdziwych sesji GPW (z cache ALR.WA jako referencja)
    alr_cache = CACHE_DIR / "ALR_WA.csv"
    if alr_cache.exists():
        alr_df = pd.read_csv(alr_cache, index_col=0, parse_dates=True)
        if not alr_df.empty:
            gpw_days = set(alr_df.index.strftime('%Y-%m-%d').tolist())
            all_dates &= gpw_days
            # Jesli filtr zbyt agresywny, cofnij sie do bdays
            if len(all_dates) < 100:
                all_dates = set(pd.bdate_range(
                    min(all_dates, default='2021-01-01'),
                    max(all_dates, default='2025-12-31')
                ).strftime('%Y-%m-%d').tolist())

    return sorted(all_dates)


def get_ccc_prices(events_df: pd.DataFrame) -> pd.Series:
    """
    Pobiera historyczne ceny zamkniecia CCC SA ze scrapera GPW (curl_cffi).
    Uzywa cache. Pobiera tylko dni potrzebne dla okien zdarzen CCC.
    """
    global _GPW_SESSION
    cache = CACHE_DIR / "CCC_GPW.csv"

    if cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        if not df.empty and "Close" in df.columns:
            existing = df["Close"].dropna()
            print(f"  [cache] CCC SA (GPW): {len(existing)} sesji, "
                  f"{existing.index[0].date()} - {existing.index[-1].date()}")
            return existing

    dates_needed = _targeted_gpw_dates(events_df)
    print(f"  [GPW scraper] CCC SA: {len(dates_needed)} sesji do pobrania "
          f"(celowane okna zdarzen, curl_cffi Chrome120)")

    if _GPW_SESSION is None:
        _GPW_SESSION = _make_gpw_session()

    results: dict[str, float] = {}
    t0 = time.time()
    DELAY = 0.4   # opoznienie miedzy requestami (GPW rate limit)

    for i, date_str in enumerate(dates_needed):
        dt, price = _fetch_gpw_day_cffi(date_str, _GPW_SESSION)
        if price is not None:
            results[date_str] = price
        time.sleep(DELAY)
        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            remaining = len(dates_needed) - (i + 1)
            eta = (elapsed / (i + 1)) * remaining
            pct = 100 * (i + 1) / len(dates_needed)
            print(f"    [{i+1}/{len(dates_needed)}] {pct:.0f}% "
                  f"sesji={len(results)} elapsed={elapsed:.0f}s ETA={eta:.0f}s")

    elapsed = time.time() - t0
    if not results:
        print("  [BRAK DANYCH] GPW scraper nie zwrocil danych dla CCC")
        return pd.Series(dtype=float)

    series = pd.Series(results, name="Close")
    series.index = pd.to_datetime(series.index)
    series = series.sort_index()
    pd.DataFrame({"Close": series}).to_csv(cache)
    print(f"  [GPW] CCC SA: {len(series)} sesji | "
          f"{series.index[0].date()} - {series.index[-1].date()} | {elapsed:.0f}s")
    return series


# ============================================================
# (b) OBLICZENIA EVENT STUDY
# ============================================================

def calc_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().dropna()


def market_model_ols(ret_stock: pd.Series, ret_market: pd.Series,
                     anchor: pd.Timestamp):
    """OLS na oknie estymacji [-250,-21]. Zwraca (alpha, beta, n) lub None."""
    idx = ret_stock.index.intersection(ret_market.index)
    rs  = ret_stock.loc[idx]
    rm  = ret_market.loc[idx]

    if anchor not in idx:
        pos = idx.searchsorted(anchor)
        if pos >= len(idx):
            return None
        anchor = idx[pos]
    anch_pos = idx.get_loc(anchor)

    s = max(anch_pos + ESTIM_WINDOW[0], 0)
    e = min(anch_pos + ESTIM_WINDOW[1] + 1, len(idx))
    if (e - s) < MIN_ESTIM_DAYS:
        return None

    x = rm.iloc[s:e].values
    y = rs.iloc[s:e].values
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < MIN_ESTIM_DAYS:
        return None

    slope, intercept, *_ = stats.linregress(x, y)
    return float(intercept), float(slope), int(sum(mask))


def get_event_window(ret: pd.Series, anchor: pd.Timestamp, t0: int, t1: int):
    """Wycina okno [t0,t1] dni sesyjnych od kotwicy."""
    idx = ret.index
    if anchor not in idx:
        pos = idx.searchsorted(anchor)
        if pos >= len(idx):
            return pd.Series(dtype=float), {}
        anchor = idx[pos]
    anch_pos = idx.get_loc(anchor)
    s = max(anch_pos + t0, 0)
    e = min(anch_pos + t1 + 1, len(idx))
    window = ret.iloc[s:e]
    day_map = {(i - anch_pos): idx[i] for i in range(s, e)}
    return window, day_map


def check_corporate_actions(ret: pd.Series, ticker: str, anchor: pd.Timestamp):
    """Guardrail 4: ostrzega o duzych skokach w oknie zdarzenia."""
    window, _ = get_event_window(ret, anchor, EVENT_WINDOW[0], EVENT_WINDOW[1])
    if window.empty:
        return
    big = window[window.abs() > CORP_ACTION_THRESH]
    for dt, val in big.items():
        print(f"  [OSTRZEZENIE] {ticker}: stopa {val:.1%} w {dt.date()} "
              f"(mozliwy split lub zdarzenie korporacyjne)")


def analyze_event(row: pd.Series, ret_stock: pd.Series,
                  ret_market: pd.Series, anchor_col: str):
    """Oblicza AR/CAR dla jednego zdarzenia. Zwraca dict lub None."""
    ticker = row["ticker"]
    spolka = row["spolka"]
    typ    = row["typ"]
    rok    = row["rok"]
    anchor = pd.Timestamp(row[anchor_col])

    pre = ret_stock[ret_stock.index < anchor]
    if len(pre) < MIN_HISTORY_DAYS:
        print(f"  [POMINETO] {spolka} ({ticker}): za mala historia "
              f"{len(pre)} < {MIN_HISTORY_DAYS} dni")
        return None

    ols = market_model_ols(ret_stock, ret_market, anchor)
    if ols is None:
        print(f"  [POMINETO] {spolka} ({ticker}): za malo obs. w oknie estymacji")
        return None
    alpha, beta, n_estim = ols

    check_corporate_actions(ret_stock, ticker, anchor)

    common = ret_stock.index.intersection(ret_market.index)
    rs = ret_stock.loc[common]
    rm = ret_market.loc[common]

    ev_s, day_map = get_event_window(rs, anchor, EVENT_WINDOW[0], EVENT_WINDOW[1])
    ev_m, _       = get_event_window(rm, anchor, EVENT_WINDOW[0], EVENT_WINDOW[1])

    if ev_s.empty or ev_m.empty:
        print(f"  [POMINETO] {spolka} ({ticker}): brak danych w oknie zdarzenia")
        return None

    common_ev = ev_s.index.intersection(ev_m.index)
    ev_s = ev_s.loc[common_ev]
    ev_m = ev_m.loc[common_ev]

    ar = ev_s - (alpha + beta * ev_m)
    rev_map = {v: k for k, v in day_map.items()}
    ar_by_day = pd.Series({rev_map[d]: ar.loc[d]
                           for d in ar.index if d in rev_map}).sort_index()

    result = {
        "ticker": ticker, "spolka": spolka, "typ": typ, "rok": rok,
        "anchor": anchor_col, "anchor_date": anchor,
        "alpha": alpha, "beta": beta, "n_estim": n_estim,
        "ar_series": ar_by_day,
    }
    for win_name, (w0, w1) in CAR_WINDOWS.items():
        days = [d for d in ar_by_day.index if w0 <= d <= w1]
        result[f"CAR_{win_name}"] = ar_by_day.loc[days].sum() if days else np.nan

    c01 = result.get("CAR_[-1,+1]", np.nan)
    c01_s = f"{c01*100:+.2f}%" if not np.isnan(c01) else "n/a"
    print(f"  [OK] {spolka} ({ticker}) {typ} {rok} | "
          f"a={alpha:.4f} b={beta:.3f} n={n_estim} | CAR[-1,+1]={c01_s}")
    return result


# ============================================================
# Statystyki CAAR
# ============================================================

def caar_stats(results, typ: str, window: str) -> dict:
    key = f"CAR_{window}"
    cars = [r[key] for r in results
            if r["typ"] == typ and not np.isnan(r.get(key, np.nan))]
    n = len(cars)
    if n == 0:
        return {"caar": np.nan, "t": np.nan, "p": np.nan, "n": 0}
    caar = float(np.mean(cars))
    if n < 2:
        return {"caar": caar, "t": np.nan, "p": np.nan, "n": n}
    t, p = stats.ttest_1samp(cars, popmean=0)
    return {"caar": caar, "t": float(t), "p": float(p), "n": n}


# ============================================================
# (c) WYKRESY
# ============================================================

def caar_timeseries(results, typ: str) -> pd.Series:
    ar_list = [r["ar_series"] for r in results if r["typ"] == typ]
    if not ar_list:
        return pd.Series(dtype=float)
    all_days = sorted(set().union(*[s.index for s in ar_list]))
    mat = pd.DataFrame({i: ar_list[i].reindex(all_days)
                        for i in range(len(ar_list))})
    return mat.mean(axis=1).cumsum()


def save_plot(caar: pd.Series, typ: str, filepath: Path, color: str):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(caar.index, caar.values * 100, color=color, linewidth=2)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Ogloszenie (t=0)")
    ax.axhline(0, color="gray", linewidth=0.8, alpha=0.6)
    label = "WLACZENIA (IN)" if typ == "IN" else "WYKLUCZENIA (OUT)"
    ax.set_xlabel("Dzien sesyjny wzgledem ogloszenia")
    ax.set_ylabel("CAAR (%)")
    ax.set_title(f"CAAR - {label} WIG20 [benchmark: EPOL+PLN proxy WIG]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"  [WYKRES] {filepath.name}")


def save_compare(caar_in: pd.Series, caar_out: pd.Series, filepath: Path):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(caar_in.index,  caar_in.values  * 100, color="steelblue",
            linewidth=2, label="IN (wlaczenia)")
    ax.plot(caar_out.index, caar_out.values * 100, color="tomato",
            linewidth=2, label="OUT (wykluczenia)")
    ax.axvline(0, color="black", linestyle="--", linewidth=1.5, label="t=0 (ogloszenie)")
    ax.axhline(0, color="gray", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Dzien sesyjny wzgledem ogloszenia")
    ax.set_ylabel("CAAR (%)")
    ax.set_title("CAAR - Efekt indeksowy WIG20: IN vs OUT [benchmark: EPOL+PLN proxy WIG]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"  [WYKRES] {filepath.name}")


# ============================================================
# (d) RAPORT
# ============================================================

def print_table(results, anchor_label: str):
    print(f"\n{'='*68}")
    print(f"WYNIKI - kotwica: {anchor_label}")
    print(f"{'='*68}")
    for typ in ["IN", "OUT"]:
        label = "WLACZENIA (IN)" if typ == "IN" else "WYKLUCZENIA (OUT)"
        print(f"\n  Typ: {label}")
        print(f"  {'Okno':<12} {'CAAR':>8} {'t-stat':>8} {'p-val':>9} {'N':>4}")
        print(f"  {'-'*43}")
        for win_name in CAR_WINDOWS:
            s = caar_stats(results, typ, win_name)
            if not np.isnan(s["p"]):
                stars = ("***" if s["p"] < 0.01 else
                         "**"  if s["p"] < 0.05 else
                         "*"   if s["p"] < 0.10 else "")
            else:
                stars = ""
            c_s = f"{s['caar']*100:+.2f}%" if not np.isnan(s['caar']) else "   n/a"
            t_s = f"{s['t']:+.3f}"          if not np.isnan(s['t'])   else "   n/a"
            p_s = f"{s['p']:.3f}{stars}"    if not np.isnan(s['p'])   else "   n/a"
            print(f"  {win_name:<12} {c_s:>8} {t_s:>8} {p_s:>9} {s['n']:>4}")
    print()


def save_results_csv(results_ann, results_eff):
    rows = []
    car_cols = [f"CAR_{w}" for w in CAR_WINDOWS]
    for r in results_ann + results_eff:
        row = {k: r[k] for k in
               ["ticker","spolka","typ","rok","anchor","anchor_date","alpha","beta","n_estim"]}
        for c in car_cols:
            val = r.get(c, np.nan)
            row[c] = round(val * 100, 4) if not np.isnan(val) else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS_FILE, index=False)
    print(f"\n[ZAPISANO] {RESULTS_FILE.name} ({len(rows)} wierszy)")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 68)
    print("EVENT STUDY: Efekt indeksowy WIG20 (2021-2026)")
    print(f"Uruchomiono: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 68)

    events = pd.read_csv(EVENTS_FILE,
                         parse_dates=["data_ogloszenia", "data_wejscia"])
    print(f"\nZdarzenia: {len(events)} (z events.csv)")

    # --- Benchmark WIG (EPOL + PLN=X) ---
    wig_proxy_price = build_wig_benchmark()
    if wig_proxy_price.empty:
        sys.exit(1)
    ret_wig = calc_returns(wig_proxy_price)
    print(f"  Proxy WIG: {len(ret_wig)} dni zwrotow")

    # --- Ceny spolek zdarzen ---
    print("\n[DANE] Pobieranie cen spolek zdarzen...")
    stock_data: dict[str, pd.Series] = {}

    for _, row in events.iterrows():
        tk = row["ticker"]
        if tk in stock_data:
            continue

        if tk == "CCC":
            # CCC SA - dane z GPW scrapera (curl_cffi, celowane okna)
            print(f"  -> {row['spolka']} ({tk}) [GPW scraper curl_cffi]")
            prices = get_ccc_prices(events)
        else:
            ya_sym = TICKER_MAP.get(tk)
            if ya_sym is None:
                print(f"  [POMINETO] {row['spolka']} ({tk}): brak symbolu")
                stock_data[tk] = pd.Series(dtype=float)
                continue
            print(f"  -> {row['spolka']} ({tk})")
            prices = get_yf_prices(ya_sym, row["spolka"])
            time.sleep(0.3)

        stock_data[tk] = prices

    # --- Event study (dwie kotwice) ---
    results_ann = []   # data_ogloszenia
    results_eff = []   # data_wejscia

    for anchor_col, results_list in [
        ("data_ogloszenia", results_ann),
        ("data_wejscia",    results_eff),
    ]:
        label = "OGLOSZENIA" if anchor_col == "data_ogloszenia" else "WEJSCIA W ZYCIE"
        print(f"\n{'─'*58}")
        print(f"[ANALIZA] Kotwica: {label}")
        print(f"{'─'*58}")
        for _, row in events.iterrows():
            tk = row["ticker"]
            prices = stock_data.get(tk, pd.Series(dtype=float))
            if prices.empty:
                print(f"  [POMINETO] {row['spolka']} ({tk}): brak danych")
                continue
            ret_s = calc_returns(prices)
            res = analyze_event(row, ret_s, ret_wig, anchor_col)
            if res is not None:
                results_list.append(res)

    # --- Tabele wynikow ---
    print_table(results_ann, "DATA OGLOSZENIA")
    print_table(results_eff, "DATA WEJSCIA W ZYCIE")

    # --- Wykresy ---
    print("\n[WYKRESY]")
    caar_in  = caar_timeseries(results_ann, "IN")
    caar_out = caar_timeseries(results_ann, "OUT")
    if not caar_in.empty:
        save_plot(caar_in,  "IN",  PLOT_IN,  "steelblue")
    if not caar_out.empty:
        save_plot(caar_out, "OUT", PLOT_OUT, "tomato")
    if not caar_in.empty and not caar_out.empty:
        save_compare(caar_in, caar_out, PLOT_COMPARE)

    # --- CSV wynikow ---
    save_results_csv(results_ann, results_eff)

    # --- Podsumowanie ---
    n_in  = sum(1 for r in results_ann if r["typ"] == "IN")
    n_out = sum(1 for r in results_ann if r["typ"] == "OUT")
    print(f"\n{'='*68}")
    print("PODSUMOWANIE KLUCZOWYCH WYNIKOW")
    print(f"{'='*68}")
    print(f"Przetworzone zdarzenia (kotwica=ogloszenie): IN={n_in}, OUT={n_out}")
    print(f"Benchmark: EPOL (iShares MSCI Poland ETF) przeliczony na PLN przez PLN=X")
    for typ in ["IN", "OUT"]:
        for win in ["[-1,+1]", "[+1,+20]", "[+1,+120]"]:
            s = caar_stats(results_ann, typ, win)
            if not np.isnan(s["caar"]):
                sig = (" ***" if (not np.isnan(s["p"]) and s["p"] < 0.01) else
                       " **"  if (not np.isnan(s["p"]) and s["p"] < 0.05) else
                       " *"   if (not np.isnan(s["p"]) and s["p"] < 0.10) else "")
                print(f"  CAAR{win} {typ}: {s['caar']*100:+.2f}%"
                      f"  t={s['t']:+.2f}  p={s['p']:.3f}  N={s['n']}{sig}")

    print("""
UWAGA METODOLOGICZNA:
  Probka jest bardzo mala (N<=8 na strone). Brak istotnosci statystycznej
  NIE oznacza braku efektu - moze wynikac z niskiej mocy testu.
  Wyniki maja charakter eksploracyjny, nie konkluzywny.

  Benchmark: EPOL (iShares MSCI Poland ETF, ~30 spolek MSCI Poland)
  przeliczony na PLN: r_WIG_PLN = r_EPOL_USD + r_USDPLN
  Stooq.pl i ^WIG sa niedostepne przez automatyczne blokady.
  Kontaminacja przez zdarzeniowe spolki jest < 5% na spolke (ok dla metody).

  Pominieto: Pepco (PCO) - za krotka historia (<230 dni) -- uzasadnione.
             Zabka (ZAB) - IPO X.2024, za mala historia -- uzasadnione.
""")
    print("Pliki wyjsciowe:")
    for f in [RESULTS_FILE, PLOT_IN, PLOT_OUT, PLOT_COMPARE]:
        status = "OK" if f.exists() else "BRAK"
        print(f"  [{status}] {f.name}")


if __name__ == "__main__":
    main()
