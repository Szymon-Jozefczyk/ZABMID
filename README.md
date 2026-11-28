# ZAB – Zadanie 1 (wersja A – zmienna ciągła): metody imputacji danych

Rozwiązanie zadania z przedmiotu *Zaawansowana analityka biznesowa – metody imputacji danych*.

## Struktura repozytorium

```text
ZABMID/
├── data/
│   └── ka01.csv                                       # zbiór danych grupy (N = 805)
├── notebooks/
│   ├── 00_raport_koncowy_ZAB_zadanie1A.ipynb          # zintegrowany raport (Pkt 1–5)
│   ├── 01_analiza_struktury.ipynb                     # PUNKT 1 – analiza struktury i braków
│   ├── 02_analiza_mechanizmu_brakow.ipynb             # PUNKT 2 – ocena mechanizmu braków
│   └── 03_ancova_imputacja_mnar.ipynb                 # PUNKT 3 – ANCOVA (MCAR / MAR / MNAR 1D i 2D)
├── src/
│   └── punkt3_ancova_mi.py                            # moduł obliczeniowy i wykresy dla Punktu 3
├── figures/                                           # wykresy fig1–fig10 (300 dpi)
├── results/                                           # tabele CSV i raport/wydruk punktów 3-5
├── kod_zadanie1A.py                                   # główny skrypt odtwarzający całe zadanie (MS Teams)
├── wydruk_wynikow_zadanie1A.txt                       # pełny wydruk wyników z konsoli (MS Teams)
├── raport_ZAB_zadanie1A.html                          # wyrenderowany raport końcowy (MS Teams)
├── requirements.txt
└── README.md
```

## Uruchomienie i przygotowanie plików do oddania

1. **Raport (HTML / PDF):**
   - Główny notebook: `notebooks/00_raport_koncowy_ZAB_zadanie1A.ipynb`.
   - Aby wykonać notebook i wygenerować raport HTML, uruchom z katalogu `ZABMID/`:
     ```powershell
     .\.venv\Scripts\python.exe -m jupyter nbconvert --to html --execute --output-dir . --output raport_ZAB_zadanie1A notebooks\00_raport_koncowy_ZAB_zadanie1A.ipynb
     ```
   - Raport HTML można otworzyć w przeglądarce i zapisać jako PDF.

2. **Kod programu i wydruk wyników:**
   - Zależności: `requirements.txt`.
   - Uruchom główny skrypt z katalogu `ZABMID/`:
     ```powershell
     .\.venv\Scripts\python.exe kod_zadanie1A.py
     ```
   - Skrypt zapisuje wyniki w `results/`, wykresy w `figures/` oraz wydruk w `wydruk_wynikow_zadanie1A.txt`.

3. **Pliki do przesłania na MS Teams:**
   - `raport_ZAB_zadanie1A.html` (lub wersja PDF),
   - `kod_zadanie1A.py` wraz z modułem `src/punkt3_ancova_mi.py` i danymi `data/ka01.csv`,
   - `wydruk_wynikow_zadanie1A.txt`.