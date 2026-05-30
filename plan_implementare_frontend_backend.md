# Plan de implementare: aplicatie web Streamlit + FastAPI + SQLite pentru INR/RON

## 1. Obiectiv

Construirea unei aplicatii web pentru prognoza cursului valutar INR/RON, cu:

- frontend Streamlit;
- backend FastAPI;
- baza de date SQLite;
- integrare cu pipeline-ul existent de antrenare modele;
- integrare cu scraperul existent pentru actualizarea datelor valutare;
- persistenta rezultatelor de antrenare, prognozelor, MAE-urilor si istoricului valutar.

Implementarea se va face doar dupa confirmarea explicita a acestui plan.

## 2. Cod existent care va fi reutilizat

Fisiere existente:

- `scrape_bnr_inr.py`
  - descarca date INR/RON de pe cursbnr.ro si salveaza CSV.
- `train_models.py`
  - ruleaza tuning, TimeSeriesCV, selectie model castigator si generare rapoarte.
- `forecast_report.py`
  - regenereaza graficele Plotly din rezultate existente.
- `src/data.py`
  - incarca si curata seria INR/RON din CSV.
- `src/cv.py`
  - creeaza fold-uri TimeSeriesCV.
- `src/models.py`
  - defineste candidate grid, fit, evaluare si predictii one-step-ahead.
- `src/metrics.py`
  - calculeaza MAE si erori absolute.
- `src/reporting.py`
  - genereaza grafice Plotly.
- `src/stability.py`
  - testeaza stabilitatea modelelor.

Strategia recomandata este sa extragem logica reutilizabila din `train_models.py` intr-un serviciu Python intern, astfel incat FastAPI si CLI-ul sa foloseasca aceeasi implementare.

## 3. Arhitectura propusa

Aplicatia va avea trei straturi:

1. Backend FastAPI
   - expune endpoint-uri HTTP pentru date, scraping, training, rezultate si grafice;
   - orchestreaza pipeline-ul de training;
   - citeste/scrie in SQLite.

2. Baza de date SQLite
   - pastreaza istoricul cursurilor;
   - pastreaza tipurile de modele;
   - pastreaza hiper-parametrii;
   - pastreaza rularile de training;
   - pastreaza prognozele si MAE-urile asociate.

3. Frontend Streamlit
   - apeleaza backend-ul FastAPI;
   - afiseaza sumarul antrenarilor;
   - declanseaza reantrenarea;
   - declanseaza scraping-ul;
   - afiseaza cursul valutar curent, tabelul istoric si graficul Plotly.

## 4. Structura propusa de fisiere

Fisiere/directoare noi propuse:

- `app/`
  - `__init__.py`
  - `database.py`
  - `schemas.py`
  - `crud.py`
  - `training_service.py`
  - `scraping_service.py`
  - `forecast_service.py`
  - `api.py`
- `streamlit_app.py`
- `run_backend.py`
- `data/`
  - `inr_ron.sqlite`
- `reports/`
  - grafice HTML generate deja sau regenerabile.

Fisiere existente care pot fi ajustate dupa aprobare:

- `train_models.py`
  - poate deveni wrapper CLI peste `app/training_service.py`.
- `forecast_report.py`
  - poate ramane util pentru regenerare manuala grafice.
- `requirements.txt`
  - va fi completat cu `fastapi`, `uvicorn`, `streamlit`, eventual `sqlalchemy`.

## 5. Schema bazei de date SQLite

### 5.1. `model_type`

Rol: catalog pentru familiile de modele.

Coloane:

- `id` INTEGER PRIMARY KEY
- `name` TEXT UNIQUE NOT NULL
  - exemple: `ARIMA`, `SARIMAX`, `ETS`
- `description` TEXT
- `created_at` TEXT NOT NULL

### 5.2. `hyperparameters`

Rol: salveaza configuratiile de hiper-parametri testate sau castigatoare.

Coloane:

- `id` INTEGER PRIMARY KEY
- `model_type_id` INTEGER NOT NULL
- `params_json` TEXT NOT NULL
- `p` INTEGER NULL
- `d` INTEGER NULL
- `q` INTEGER NULL
- `P` INTEGER NULL
- `D` INTEGER NULL
- `Q` INTEGER NULL
- `s` INTEGER NULL
- `trend` TEXT NULL
- `seasonal` TEXT NULL
- `seasonal_periods` INTEGER NULL
- `damped_trend` INTEGER NULL
- `created_at` TEXT NOT NULL

Nota: se pastreaza atat campuri normalizate pentru filtrare rapida, cat si `params_json` pentru flexibilitate.

### 5.3. `runs`

Rol: istoric rulari de training.

Coloane:

- `id` INTEGER PRIMARY KEY
- `timestamp` TEXT NOT NULL
- `model_type_id` INTEGER NOT NULL
- `hyperparameters_id` INTEGER NOT NULL
- `mae` REAL NOT NULL
- `mae_std` REAL NULL
- `backtest_mae` REAL NULL
- `winner` INTEGER NOT NULL DEFAULT 0
- `stable` INTEGER NOT NULL DEFAULT 0
- `stability_reasons` TEXT NULL
- `chart_path` TEXT NULL
- `model_path` TEXT NULL
- `metadata_json` TEXT NULL

### 5.4. `exchange_rates`

Rol: istoric curs valutar INR/RON.

Coloane:

- `id` INTEGER PRIMARY KEY
- `rate_date` TEXT UNIQUE NOT NULL
- `value` REAL NOT NULL
- `variation_abs` REAL NULL
- `variation_pct` REAL NULL
- `source` TEXT NOT NULL DEFAULT `bnr`
- `created_at` TEXT NOT NULL
- `updated_at` TEXT NOT NULL

### 5.5. `forecasts`

Rol: predictii one-step-ahead si intervale.

Coloane:

- `id` INTEGER PRIMARY KEY
- `run_id` INTEGER NOT NULL
- `forecast_date` TEXT NOT NULL
- `actual_value` REAL NULL
- `predicted_value` REAL NOT NULL
- `absolute_error` REAL NULL
- `confidence_lower_95` REAL NULL
- `confidence_upper_95` REAL NULL
- `prediction_lower_95` REAL NULL
- `prediction_upper_95` REAL NULL
- `created_at` TEXT NOT NULL

### 5.6. `mae_history`

Rol: stocare granulara a MAE-urilor pe fold/backtest/model.

Coloane:

- `id` INTEGER PRIMARY KEY
- `run_id` INTEGER NOT NULL
- `scope` TEXT NOT NULL
  - exemple: `cv_fold`, `cv_mean`, `backtest`
- `fold_number` INTEGER NULL
- `mae` REAL NOT NULL
- `created_at` TEXT NOT NULL

## 6. Backend FastAPI

Endpoint-uri propuse:

- `GET /health`
  - verifica daca API-ul si baza de date raspund.

- `GET /rates`
  - returneaza istoricul cursului valutar, cu parametri optionali `limit`, `start_date`, `end_date`.

- `GET /rates/latest`
  - returneaza ultimul curs valutar disponibil.

- `POST /rates/scrape`
  - ruleaza scraperul existent;
  - actualizeaza CSV-ul;
  - importa datele noi in SQLite;
  - returneaza numarul de randuri inserate/actualizate.

- `POST /models/retrain`
  - ruleaza reantrenarea tuturor modelelor;
  - actualizeaza tabelele `runs`, `hyperparameters`, `forecasts`, `mae_history`;
  - marcheaza modelul castigator;
  - returneaza sumarul rularii.

- `GET /models/runs`
  - returneaza istoricul rularilor cu model, data, MAE, stabilitate si winner.

- `GET /models/best`
  - returneaza cea mai recenta rulare castigatoare.

- `GET /forecasts/latest`
  - returneaza prognozele pentru cele mai recente 14 business days.

- `GET /charts/latest`
  - returneaza path-ul sau continutul graficului Plotly pentru ultima rulare castigatoare.

## 7. Servicii backend

### 7.1. `database.py`

Responsabilitati:

- initializare conexiune SQLite;
- creare tabele daca nu exista;
- management tranzactii;
- seed pentru `model_type`.

Implementare recomandata:

- varianta simpla: `sqlite3` din standard library;
- varianta mai structurata: SQLAlchemy Core/ORM.

Recomandare: pentru acest proiect, `sqlite3` este suficient si pastreaza dependintele mai mici.

### 7.2. `training_service.py`

Responsabilitati:

- reutilizeaza `src.data`, `src.cv`, `src.models`, `src.metrics`, `src.reporting`;
- ruleaza toate familiile de modele;
- selecteaza castigatorul stabil cu MAE minim;
- salveaza artefactele in `models/` si `reports/`;
- persista rezultatele in SQLite.

Output intern:

- model castigator;
- tabel metrici;
- backtest predictions;
- path catre chart;
- metadata.

### 7.3. `scraping_service.py`

Responsabilitati:

- apeleaza functiile din `scrape_bnr_inr.py`;
- salveaza/actualizeaza `bnr_inr.csv`;
- importa datele in tabela `exchange_rates`;
- returneaza statistici despre actualizare.

### 7.4. `forecast_service.py`

Responsabilitati:

- citeste ultima rulare castigatoare;
- returneaza ultimele 14 business days cu valori reale, predictii si intervale;
- construieste grafic Plotly pentru frontend daca este nevoie.

## 8. Frontend Streamlit

Pagina principala va include:

1. Header operational
   - ultimul curs valutar INR/RON;
   - data ultimei observatii;
   - model castigator curent;
   - MAE backtest.

2. Actiuni
   - buton `Scrape date valutare`;
   - buton `Reantreneaza toate modelele`;
   - indicator de progres/status pentru actiuni lungi.

3. Sumar antrenare modele
   - tabel cu:
     - data rulare;
     - nume model;
     - hiper-parametri;
     - MAE;
     - stabilitate;
     - winner.

4. Date curs valutar
   - tabel cu istoricul INR/RON;
   - filtrare dupa perioada;
   - ultimele N randuri vizibile implicit.

5. Grafic Plotly
   - istoric recent;
   - prognoza one-step-ahead pentru cele mai recente 14 business days;
   - interval de incredere 95%;
   - interval de predictie 95%;
   - hover cu real, predictie, eroare absoluta.

6. Diagnostic
   - link-uri catre graficele generate:
     - evolutie MAE pe fold-uri;
     - histograma erori;
     - reziduuri in timp;
     - real vs predictie.

## 9. Fluxuri functionale

### 9.1. Initializare aplicatie

1. Pornire backend FastAPI.
2. Creare DB daca nu exista.
3. Import initial din `bnr_inr.csv` in `exchange_rates`, daca tabela este goala.
4. Pornire Streamlit.
5. Frontend-ul citeste datele prin API.

### 9.2. Scraping date valutare

1. Utilizatorul apasa `Scrape date valutare`.
2. Streamlit apeleaza `POST /rates/scrape`.
3. Backend-ul ruleaza scraperul.
4. CSV-ul este actualizat.
5. Datele sunt importate/upsert in SQLite.
6. Frontend-ul reincarca tabelul si ultimul curs.

### 9.3. Reantrenare modele

1. Utilizatorul apasa `Reantreneaza toate modelele`.
2. Streamlit apeleaza `POST /models/retrain`.
3. Backend-ul ruleaza pipeline-ul complet.
4. Rezultatele CV si backtest sunt salvate in DB.
5. Modelul castigator este marcat in `runs`.
6. Predictiile sunt salvate in `forecasts`.
7. Graficul Plotly este regenerat.
8. Frontend-ul actualizeaza sumarul si graficul.

## 10. Integrarea cu pipeline-ul existent

Modificare recomandata dupa aprobare:

- extragerea logicii din `train_models.py` intr-o functie:

```python
run_training_pipeline(csv_path, models_dir, reports_dir, cv_splits, cv_test_size, backtest_size)
```

Aceasta functie va returna un obiect/dict cu:

- `series_info`;
- `metrics`;
- `best_candidate`;
- `best_model_metadata`;
- `backtest_predictions`;
- `chart_path`;
- `model_path`.

Avantaj:

- CLI-ul ramane functional;
- FastAPI foloseste aceeasi logica;
- se evita duplicarea codului.

## 11. Persistenta rezultatelor de training

Pentru fiecare rulare completa:

1. Se insereaza sau reutilizeaza `model_type`.
2. Se insereaza hiper-parametrii fiecarei configuratii relevante.
3. Se insereaza in `runs` cate un rand pentru fiecare configuratie evaluata sau cel putin pentru top configuratii plus castigator.
4. Se marcheaza `winner=1` pentru modelul castigator.
5. Se salveaza predictiile finale in `forecasts`.
6. Se salveaza MAE-urile pe fold in `mae_history`.

Recomandare:

- pentru audit complet, se salveaza toate configuratiile evaluate in `runs`;
- daca DB-ul devine prea mare, se poate pastra doar top N plus castigator.

## 12. Actualizarea `requirements.txt`

Dependinte care vor fi adaugate dupa aprobare:

- `fastapi`
- `uvicorn`
- `streamlit`
- `requests`
- `pandas`
- `numpy`
- `statsmodels`
- `plotly`

Optional:

- `sqlalchemy`, daca se decide folosirea ORM/Core in loc de `sqlite3`;
- `python-multipart`, doar daca apar upload-uri de fisiere.

## 13. Comenzi de rulare propuse

Backend:

```powershell
.venv\Scripts\python.exe -m uvicorn app.api:app --reload --host 127.0.0.1 --port 8000
```

Frontend:

```powershell
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

## 14. Testare si verificare

Verificari recomandate:

- import CSV initial in SQLite;
- endpoint `GET /rates/latest`;
- endpoint `GET /rates`;
- scraping cu actualizare DB;
- reantrenare modele prin API;
- persistenta in `runs`, `hyperparameters`, `forecasts`, `mae_history`;
- frontend afiseaza ultimul curs;
- frontend afiseaza tabelul de cursuri;
- frontend afiseaza sumarul antrenarilor;
- frontend declanseaza reantrenarea;
- frontend afiseaza graficul Plotly pentru ultimele 14 business days.

## 15. Riscuri si decizii de validat

Riscuri:

- training-ul complet poate dura cateva minute, deci endpoint-ul `POST /models/retrain` poate bloca request-ul.
- scraping-ul depinde de disponibilitatea site-ului sursa.
- Streamlit si FastAPI trebuie pornite ca doua procese separate.
- SQLite este suficient pentru local/single-user, dar nu este ideal pentru multi-user concurent.

Decizii recomandate:

- prima versiune ruleaza training sincron, cu mesaj clar de progres in Streamlit;
- ulterior se poate introduce job queue simplu sau background task FastAPI;
- se foloseste `sqlite3` initial, pentru simplitate;
- se pastreaza CSV-ul ca sursa compatibila cu pipeline-ul existent, dar SQLite devine sursa pentru frontend.

## 16. Criterii de acceptare

Implementarea va fi considerata finalizata cand:

- exista backend FastAPI functional;
- exista frontend Streamlit functional;
- SQLite se initializeaza automat;
- tabelele cerute exista;
- datele valutare sunt afisate in tabel;
- ultimul curs valutar este vizibil in UI;
- scraping-ul actualizeaza CSV-ul si baza de date;
- reantrenarea poate fi declansata din frontend;
- rezultatele antrenarilor sunt salvate in `runs`;
- hiper-parametrii sunt salvati in `hyperparameters`;
- modelul castigator este indicat clar;
- prognozele si MAE-urile sunt salvate in baza de date;
- graficul Plotly arata istoricul si prognoza one-step-ahead pentru cele mai recente 14 business days;
- aplicatia poate fi pornita local cu comenzi documentate.

## 17. Urmatorul pas

Dupa confirmarea explicita a acestui plan, se poate trece la implementare.
