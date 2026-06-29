# Efekt indeksowy WIG20 — analiza zdarzeń (2021–2026)

Projekt zaliczeniowy z finansów ilościowych. Sprawdzam, czy włączenie lub wykluczenie spółki z indeksu WIG20 wpływa na jej kurs i czy efekt jest asymetryczny — to znaczy, czy spółki włączane zachowują się inaczej niż wykluczane.

---

## Pytanie badawcze

Czy wokół ogłoszenia zmiany składu WIG20 pojawia się nadzwyczajna stopa zwrotu (abnormal return)? I czy jest ona inna dla spółek wchodzących niż wychodzących?

Dodatkowy kontekst: Greenwood i Sammon (2024) opisali zjawisko zanikającego efektu indeksowego — kiedyś samo dodanie spółki do indeksu napędzało jej kurs, dziś efekt jest słabszy, bo fundusze pasywne przewidują zmiany z wyprzedzeniem. Chciałem zobaczyć, jak to wygląda na polskim rynku.

---

## Dane

**Zdarzenia:** 16 zmian składu WIG20 z lat 2021–2026 (z komunikatów GPW Benchmark). Po odfiltrowaniu spółek z za krótką historią notowań zostało **6 włączeń** i **8 wykluczeń**.

**Ceny akcji:** Yahoo Finance (sufiks `.WA` dla GPW). Dane dla CCC SA nie były dostępne przez Yahoo Finance, więc pobrano je osobnym skryptem bezpośrednio z archiwum GPW (`www.gpw.pl/archiwum-notowan`).

**Benchmark rynkowy:** chciałem użyć indeksu WIG, ale stooq.pl blokuje automatyczne pobieranie (challenge JavaScript). Zamiast tego użyłem ETF-u **EPOL** (iShares MSCI Poland, notowany w USD) i przeliczam go na PLN dodając stopę zmiany kursu USDPLN z Yahoo Finance:

```
r_WIG_proxy = r_EPOL_USD + r_USDPLN
```

To sprawia, że benchmark jest w tej samej walucie co polskie akcje. EPOL śledzi ~30 największych polskich spółek, więc koreluje blisko z WIG.

**Pominięto uzasadnione:** Pepco — za mała historia notowań (IPO dopiero w maju 2021, zbyt blisko zdarzenia w marcu 2022); Żabka — IPO w październiku 2024, zdarzenie w marcu 2025.

---

## Metoda

Standardowa analiza zdarzeń (event study) z modelem rynkowym.

**Krok 1 — model rynkowy:** dla każdej spółki szacuję OLS na oknie **[−250, −21] dni sesyjnych** przed ogłoszeniem (luka 20 dni, żeby ewentualny run-up przed zmianą nie zatruł estymacji):

```
R_spolka = α + β · R_benchmark + ε
```

**Krok 2 — nadzwyczajne stopy zwrotu (AR):** w oknie zdarzenia obliczam różnicę między rzeczywistą a przewidywaną stopą:

```
AR_t = R_spolka_t − (α + β · R_benchmark_t)
```

**Krok 3 — CAR / CAAR:** sumuję AR w różnych pod-oknach (CAR dla każdego zdarzenia), potem liczę średnią po wszystkich zdarzeniach danego typu (CAAR). Istotność sprawdzam t-testem przekrojowym.

**Kotwica:** data ogłoszenia (rynek reaguje wtedy, nie w dniu wejścia w życie). Wyniki z kotwicą na dacie wejścia w życie dołączam pomocniczo.

---

## Wyniki

### CAAR — kotwica: data ogłoszenia

| Okno | CAAR włączenia (N=6) | t-stat | p-val | CAAR wykluczenia (N=8) | t-stat | p-val |
|---|---|---|---|---|---|---|
| [−1, +1] | −3,86% | −1,44 | 0,208 | +0,34% | +0,18 | 0,861 |
| [0, +1] | −0,88% | −0,81 | 0,457 | +0,42% | +0,36 | 0,731 |
| [−5, +5] | −8,60% | −1,99 | 0,103 | +4,05% | +1,01 | 0,346 |
| [−20, −1] | −9,98% | −2,43 | 0,059\* | +5,65% | +0,91 | 0,392 |
| [+1, +20] | −7,49% | −1,76 | 0,138 | +2,09% | +1,12 | 0,300 |
| [+1, +60] | **−27,70%** | **−3,58** | **0,016\*\*** | **+12,46%** | **+2,70** | **0,031\*\*** |
| [+1, +120] | **−56,72%** | **−2,83** | **0,037\*\*** | +14,12% | +1,67 | 0,140 |

\* p < 0,10 &nbsp; \*\* p < 0,05

### Wykresy

Plik `plot_IN.png` — CAAR dla włączeń, `plot_OUT.png` — dla wykluczeń, `plot_compare.png` — porównanie na jednym wykresie.

---

## Wnioski

Wyniki sugerują wyraźną asymetrię.

**Spółki włączane do WIG20** tracą w stosunku do rynku. Po 60 dniach CAAR wynosi −28%, po 120 dniach −57% (p < 0,05). Widać też dryf ujemny już przed ogłoszeniem (−10% w oknie [−20, −1]), co może oznaczać, że spółki bywają dodawane po osiągnięciu szczytu. W krótkim oknie [−1, +1] efekt jest nieistotny statystycznie — czyli brak wyraźnej "premii ogłoszeniowej", jakiej można by się spodziewać po klasycznym efekcie indeksowym.

**Spółki wykluczane z WIG20** zachowują się odwrotnie: po 60 dniach CAAR wynosi +12% (p = 0,031), co sugeruje, że rynek przewartościowuje negatywną informację o wypadnięciu z indeksu, a kurs następnie się odbudowuje.

Ten wzorzec jest spójny z tym, co opisali Greenwood i Sammon (2024): klasyczny efekt indeksowy (szybki wzrost kursu przy włączeniu) zanikł. W tej próbie włączenie do WIG20 nie premiuje — raczej zapowiada długoterminowe underperformance.

---

## Ograniczenia

Próba jest naprawdę mała — 6 włączeń i 8 wykluczeń. To są główne ograniczenia:

- **Mała liczba obserwacji.** t-test ma małą moc przy N < 10. Statystyczna nieistotność w krótkich oknach (±1 dzień) niekoniecznie oznacza brak efektu — może po prostu oznaczać brak danych.
- **Benchmark nie jest indeksem WIG.** Użyłem EPOL przeliczonego na PLN jako przybliżenia. EPOL zawiera część spółek ze zdarzeń (np. ALR, MBK), co może nieznacznie zaburzać estymację modelu rynkowego.
- **Silny efekt w długich oknach może być podatny na inne czynniki.** W horyzoncie 120 dni na kurs wpływa dużo więcej niż sama zmiana składu indeksu.
- **Część zdarzeń pominięta.** Pepco i Żabka wypadły z próby ze względu na krótką historię notowań. To systematycznie wyklucza "nowe" spółki, które mogą zachowywać się inaczej niż stare.
- **Daty ogłoszeń z 2021 i 2023 są przybliżone** (szacowane jako data wejścia minus 15 dni roboczych), co może wprowadzać błąd w kotwicę.

---

## Struktura plików

```
wig20-event-study/
├── event_study.py      # główny skrypt
├── events.csv          # tabela zdarzeń (ręcznie uzupełniona)
├── results.csv         # wyniki CAR dla każdego zdarzenia
├── plot_IN.png         # wykres CAAR — włączenia
├── plot_OUT.png        # wykres CAAR — wykluczenia
├── plot_compare.png    # porównanie IN vs OUT
├── cache/              # lokalne pliki CSV z danymi (ignorowane przez git)
└── README.md
```

## Uruchomienie

```bash
pip install pandas numpy scipy matplotlib yfinance requests curl_cffi
python event_study.py
```

Przy pierwszym uruchomieniu skrypt pobiera dane z internetu i zapisuje je w `cache/`. Kolejne uruchomienia używają cache (dużo szybsze). Wyjątek: przy pierwszym uruchomieniu pobieranie danych CCC SA z GPW trwa ok. 15 minut.
