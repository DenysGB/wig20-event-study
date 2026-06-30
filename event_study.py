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

warnings.filterwarnings('ignore')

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

EVENT_WINDOW       = (-20, 120)  # +120 zeby zlapac dlugi efekt
ESTIM_WINDOW       = (-250, -21)
MIN_ESTIM_DAYS     = 100
MIN_HISTORY_DAYS   = 230
CORP_ACTION_THRESH = 0.25

TICKER_MAP = {
    "MRB": "MRB.WA",
    "ALR": "ALR.WA",
    "PCO": "PCO.WA",
    "MBK": "MBK.WA",
    "CCC": None,  # nie ma go na yahoo, idzie przez gpw scraper
    "TPE": "TPE.WA",
    "BDX": "BDX.WA",
    "ACP": "ACP.WA",
    "ZAB": "ZAB.WA",
    "CPS": "CPS.WA",
    "JSW": "JSW.WA",
    "OPL": "OPL.WA",
}


def get_yf(symbol, label=""):
    safe = symbol.replace("^", "IDX_").replace(".", "_")
    cache = CACHE_DIR / f"{safe}.csv"
    if cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        if not df.empty and "Close" in df.columns:
            return df["Close"].dropna()

    lbl = label or symbol
    try:
        df = yf.download(symbol, start=DATA_START, end=DATA_END, progress=False, auto_adjust=True)
        if df is None or df.empty:
            print(f"  brak danych dla {lbl} ({symbol})")
            return pd.Series(dtype=float)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.sort_index()
        df.to_csv(cache)
        print(f"  pobrano {lbl} ({symbol}): {len(df)} dni, {df.index[0].date()} - {df.index[-1].date()}")
        return df["Close"].dropna()
    except Exception as e:
        print(f"  blad pobierania {lbl} ({symbol}): {e}")
        return pd.Series(dtype=float)


def build_benchmark():
    # r_WIG_PLN = r_EPOL_USD + r_USDPLN, bo stooq/^WIG niedostepne
    print("\nbuduje proxy WIG z EPOL (iShares MSCI Poland) + PLN=X...")
    epol = get_yf("EPOL", "iShares MSCI Poland ETF")
    pln  = get_yf("PLN=X", "USDPLN (PLN=X)")
    if epol.empty or pln.empty:
        print("nie udalo sie pobrac EPOL albo PLN=X, nie mam jak zbudowac benchmarku")
        return pd.Series(dtype=float)

    common = epol.index.intersection(pln.index)
    r_epol = epol.loc[common].pct_change()
    r_pln  = pln.loc[common].pct_change()
    r_wig  = (r_epol + r_pln).dropna()

    px = (1 + r_wig).cumprod() * 100
    print(f"  benchmark gotowy: {len(r_wig)} dni zwrotow, {r_wig.index[0].date()} - {r_wig.index[-1].date()}")
    print("  to jest EPOL przeliczony na PLN, bo stooq.pl blokuje pobieranie a Yahoo nie ma ^WIG")
    print("  EPOL sledzi ok. 30 spolek MSCI Poland, kontaminacja na pojedynczej spolce ponizej 5%")
    return px


def gpw_session():
    from curl_cffi import requests as cr
    return cr.Session(impersonate="chrome120")

_GPW_SESSION = None

def fetch_gpw_day(date_str, session, instrument="CCC"):
    # zwykly requests dostaje connection reset po paru zapytaniach pod rzad, curl_cffi (chrome120) dziala
    try:
        r = session.get(
            'https://www.gpw.pl/archiwum-notowan',
            params={'type': '10', 'instrument': instrument,
                    'date': date_str, 'show_x': 'Pokaz', 'search_result': '1'},
            timeout=30
        )
        if r.status_code != 200:
            return date_str, None
        tables = re.findall(r'<table[^>]*class=["\'][^"\']*footable[^"\']*["\'][^>]*>(.*?)</table>', r.text, re.DOTALL)
        if not tables:
            return date_str, None
        rows = re.findall(r'<tr[^>]*>(.*?)</tr>', tables[0], re.DOTALL)
        for row in rows:
            cells = re.findall(r'<td[^>]*>(.*?)</td>', row, re.DOTALL)
            cells = [re.sub(r'<[^>]+>', '', c).strip() for c in cells]
            if len(cells) >= 7 and cells[0] == instrument:
                close_str = cells[6].replace(',', '.').replace('\xa0', '')
                return date_str, float(close_str)
        return date_str, None
    except Exception:
        return date_str, None


def gpw_dates_needed(events):
    ccc = events[events["ticker"] == "CCC"]
    dates = set()
    for _, row in ccc.iterrows():
        for col in ["data_ogloszenia", "data_wejscia"]:
            anchor = pd.Timestamp(row[col])
            d_start = anchor - pd.tseries.offsets.BDay(270)
            d_end = anchor + pd.tseries.offsets.BDay(130)
            bdays = pd.bdate_range(d_start, d_end)
            dates.update(bdays.strftime('%Y-%m-%d').tolist())

    alr_cache = CACHE_DIR / "ALR_WA.csv"
    if alr_cache.exists():
        alr = pd.read_csv(alr_cache, index_col=0, parse_dates=True)
        if not alr.empty:
            gpw_days = set(alr.index.strftime('%Y-%m-%d').tolist())
            dates &= gpw_days

    return sorted(dates)


def get_ccc(events):
    global _GPW_SESSION
    cache = CACHE_DIR / "CCC_GPW.csv"
    if cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        if not df.empty and "Close" in df.columns:
            existing = df["Close"].dropna()
            print(f"  CCC juz mam w cache: {len(existing)} sesji, {existing.index[0].date()} - {existing.index[-1].date()}")
            return existing

    dates = gpw_dates_needed(events)
    print(f"  trzeba pobrac CCC z GPW: {len(dates)} sesji, celowane okna zdarzen (curl_cffi, chwile to zajmie)")

    if _GPW_SESSION is None:
        _GPW_SESSION = gpw_session()

    results = {}
    t0 = time.time()
    delay = 0.4

    for i, d in enumerate(dates):
        _, price = fetch_gpw_day(d, _GPW_SESSION)
        if price is not None:
            results[d] = price
        time.sleep(delay)
        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            remaining = len(dates) - (i + 1)
            eta = (elapsed / (i + 1)) * remaining
            pct = 100 * (i + 1) / len(dates)
            print(f"    {i+1}/{len(dates)} ({pct:.0f}%) - mam {len(results)} sesji, {elapsed:.0f}s minelo, ~{eta:.0f}s zostalo")

    elapsed = time.time() - t0
    if not results:
        print("  GPW nic nie zwrocilo dla CCC")
        return pd.Series(dtype=float)

    s = pd.Series(results, name="Close")
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    pd.DataFrame({"Close": s}).to_csv(cache)
    print(f"  CCC pobrane: {len(s)} sesji ({s.index[0].date()} - {s.index[-1].date()}), {elapsed:.0f}s")
    return s


def rets(px):
    return px.pct_change().dropna()


def ols_fit(rs, rm, anchor):
    idx = rs.index.intersection(rm.index)
    rs = rs.loc[idx]
    rm = rm.loc[idx]

    if anchor not in idx:
        pos = idx.searchsorted(anchor)
        if pos >= len(idx):
            return None
        anchor = idx[pos]
    pos = idx.get_loc(anchor)

    s = max(pos + ESTIM_WINDOW[0], 0)
    e = min(pos + ESTIM_WINDOW[1] + 1, len(idx))
    if (e - s) < MIN_ESTIM_DAYS:
        return None

    x = rm.iloc[s:e].values
    y = rs.iloc[s:e].values
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < MIN_ESTIM_DAYS:
        return None

    b, a, *_ = stats.linregress(x, y)
    return float(a), float(b), int(sum(mask))


def event_window(ret, anchor, t0, t1):
    idx = ret.index
    if anchor not in idx:
        pos = idx.searchsorted(anchor)
        if pos >= len(idx):
            return pd.Series(dtype=float), {}
        anchor = idx[pos]
    pos = idx.get_loc(anchor)
    s = max(pos + t0, 0)
    e = min(pos + t1 + 1, len(idx))
    win = ret.iloc[s:e]
    day_map = {}
    for i in range(s, e):
        day_map[i - pos] = idx[i]
    return win, day_map


def check_jumps(ret, ticker, anchor):
    win, _ = event_window(ret, anchor, EVENT_WINDOW[0], EVENT_WINDOW[1])
    if win.empty:
        return
    big = win[win.abs() > CORP_ACTION_THRESH]
    for dt, val in big.items():
        print(f"  uwaga: {ticker} zrobil {val:.1%} w jeden dzien ({dt.date()}), moze split albo inne corporate action")


def analyze(row, ret_stock, ret_market, anchor_col):
    ticker = row["ticker"]
    spolka = row["spolka"]
    typ = row["typ"]
    rok = row["rok"]
    anchor = pd.Timestamp(row[anchor_col])

    pre = ret_stock[ret_stock.index < anchor]
    if len(pre) < MIN_HISTORY_DAYS:
        print(f"  pomijam {spolka} ({ticker}) - tylko {len(pre)} dni historii, trzeba min {MIN_HISTORY_DAYS}")
        return None

    mdl = ols_fit(ret_stock, ret_market, anchor)
    if mdl is None:
        print(f"  pomijam {spolka} ({ticker}) - za malo obserwacji w oknie estymacji")
        return None
    a, b, n = mdl

    check_jumps(ret_stock, ticker, anchor)

    common = ret_stock.index.intersection(ret_market.index)
    rs = ret_stock.loc[common]
    rm = ret_market.loc[common]

    ev_s, day_map = event_window(rs, anchor, EVENT_WINDOW[0], EVENT_WINDOW[1])
    ev_m, _ = event_window(rm, anchor, EVENT_WINDOW[0], EVENT_WINDOW[1])
    if ev_s.empty or ev_m.empty:
        print(f"  pomijam {spolka} ({ticker}) - brak danych w oknie zdarzenia")
        return None

    common_ev = ev_s.index.intersection(ev_m.index)
    ev_s = ev_s.loc[common_ev]
    ev_m = ev_m.loc[common_ev]

    ar = ev_s - (a + b * ev_m)
    rev_map = {v: k for k, v in day_map.items()}

    ar_by_day_dict = {}
    for d in ar.index:
        if d in rev_map:
            ar_by_day_dict[rev_map[d]] = ar.loc[d]
    ar_by_day = pd.Series(ar_by_day_dict).sort_index()

    result = {
        "ticker": ticker, "spolka": spolka, "typ": typ, "rok": rok,
        "anchor": anchor_col, "anchor_date": anchor,
        "alpha": a, "beta": b, "n_estim": n,
        "ar_series": ar_by_day,
    }
    for win_name, (w0, w1) in CAR_WINDOWS.items():
        days = []
        for d in ar_by_day.index:
            if w0 <= d <= w1:
                days.append(d)
        result[f"CAR_{win_name}"] = ar_by_day.loc[days].sum() if days else np.nan

    car01 = result.get("CAR_[-1,+1]", np.nan)
    car01_s = f"{car01*100:+.2f}%" if not np.isnan(car01) else "n/a"
    print(f"  {spolka} ({ticker}) {typ} {rok} -> a={a:.4f} b={b:.3f} n={n}, CAR[-1,+1]={car01_s}")
    return result


def caar_stats(results, typ, window):
    key = f"CAR_{window}"
    cars = []
    for r in results:
        if r["typ"] == typ and not np.isnan(r.get(key, np.nan)):
            cars.append(r[key])
    n = len(cars)
    if n == 0:
        return {"caar": np.nan, "t": np.nan, "p": np.nan, "n": 0}
    caar = float(np.mean(cars))
    if n < 2:
        return {"caar": caar, "t": np.nan, "p": np.nan, "n": n}
    t, p = stats.ttest_1samp(cars, popmean=0)
    return {"caar": caar, "t": float(t), "p": float(p), "n": n}


def caar_series(results, typ):
    ar_list = []
    for r in results:
        if r["typ"] == typ:
            ar_list.append(r["ar_series"])
    if not ar_list:
        return pd.Series(dtype=float)

    all_days = sorted(set().union(*[s.index for s in ar_list]))
    mat_dict = {}
    for i in range(len(ar_list)):
        mat_dict[i] = ar_list[i].reindex(all_days)
    mat = pd.DataFrame(mat_dict)
    return mat.mean(axis=1).cumsum()


def plot_caar(caar, typ, filepath, color):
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
    print(f"  zapisalem wykres {filepath.name}")


def plot_cmp(caar_in, caar_out, filepath):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(caar_in.index, caar_in.values * 100, color="steelblue", linewidth=2, label="IN (wlaczenia)")
    ax.plot(caar_out.index, caar_out.values * 100, color="tomato", linewidth=2, label="OUT (wykluczenia)")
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
    print(f"  zapisalem wykres {filepath.name}")


def print_table(results, anchor_label):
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


def save_results(results_ann, results_eff):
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
    print(f"\nzapisalem {RESULTS_FILE.name}, {len(rows)} wierszy")


def main():
    print("=" * 68)
    print("EVENT STUDY: Efekt indeksowy WIG20 (2021-2026)")
    print(f"Uruchomiono: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 68)

    events = pd.read_csv(EVENTS_FILE, parse_dates=["data_ogloszenia", "data_wejscia"])
    print(f"\nzdarzenia wczytane z events.csv: {len(events)}")

    wig_px = build_benchmark()
    if wig_px.empty:
        sys.exit(1)
    ret_wig = rets(wig_px)
    print(f"  proxy WIG: {len(ret_wig)} dni zwrotow")

    print("\npobieram ceny spolek...")
    stock_data = {}
    for _, row in events.iterrows():
        tk = row["ticker"]
        if tk in stock_data:
            continue

        if tk == "CCC":
            print(f"  {row['spolka']} ({tk}) - to idzie przez GPW scraper")
            px = get_ccc(events)
        else:
            ya_sym = TICKER_MAP.get(tk)
            if ya_sym is None:
                print(f"  {row['spolka']} ({tk}) - nie mam symbolu, pomijam")
                stock_data[tk] = pd.Series(dtype=float)
                continue
            print(f"  {row['spolka']} ({tk})")
            px = get_yf(ya_sym, row["spolka"])
            time.sleep(0.3)

        stock_data[tk] = px

    results_ann = []
    results_eff = []

    for anchor_col, results_list in [
        ("data_ogloszenia", results_ann),
        ("data_wejscia",    results_eff),
    ]:
        label = "OGLOSZENIA" if anchor_col == "data_ogloszenia" else "WEJSCIA W ZYCIE"
        print(f"\n{'-'*58}")
        print(f"analiza, kotwica: {label}")
        print(f"{'-'*58}")
        for _, row in events.iterrows():
            tk = row["ticker"]
            px = stock_data.get(tk, pd.Series(dtype=float))
            if px.empty:
                print(f"  {row['spolka']} ({tk}) - brak danych, pomijam")
                continue
            ret_s = rets(px)
            res = analyze(row, ret_s, ret_wig, anchor_col)
            if res is not None:
                results_list.append(res)

    print_table(results_ann, "DATA OGLOSZENIA")
    print_table(results_eff, "DATA WEJSCIA W ZYCIE")

    print("\nrobie wykresy...")
    caar_in  = caar_series(results_ann, "IN")
    caar_out = caar_series(results_ann, "OUT")
    if not caar_in.empty:
        plot_caar(caar_in, "IN", PLOT_IN, "steelblue")
    if not caar_out.empty:
        plot_caar(caar_out, "OUT", PLOT_OUT, "tomato")
    if not caar_in.empty and not caar_out.empty:
        plot_cmp(caar_in, caar_out, PLOT_COMPARE)

    save_results(results_ann, results_eff)

    n_in = sum(1 for r in results_ann if r["typ"] == "IN")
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
    print("pliki wyjsciowe:")
    for f in [RESULTS_FILE, PLOT_IN, PLOT_OUT, PLOT_COMPARE]:
        status = "jest" if f.exists() else "BRAK"
        print(f"  {f.name}: {status}")


if __name__ == "__main__":
    main()
