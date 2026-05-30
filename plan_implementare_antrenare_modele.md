# Plan de implementare: antrenare modele INR/RON one-step-ahead

## 1. Obiectiv

Construirea unei linii automate de reantrenare pentru prognoza one-step-ahead a cursului valutar INR/RON, folosind cel mai recent CSV disponibil (`bnr_inr.csv`), cu optimizarea hiper-parametrilor prin validare specifica seriilor temporale si selectie pe baza MAE.

Modelele evaluate:

- ARIMA `(p,d,q)`
- SARIMAX cu componenta sezoniera, fara variabile exogene initiale
- Exponential Smoothing

Modelul final trebuie sa fie stabil si sa aiba MAE cat mai mic.

## 2. Constrangeri confirmate

- Nu se scrie cod de antrenare pana la aprobarea explicita a acestui plan.
- Codul va fi generat doar dupa aprobarea planului si dupa o cerere explicita de implementare.
- CSV-ul curent este `bnr_inr.csv`.
- Coloanele observate in CSV:
  - `Data`
  - `Valoare INR (exprimată in lei)`
  - `Variație`

Nota: primele linii indica posibilitatea ca variatia sa fie exportata in doua campuri separate, de exemplu valoare absoluta si procent. Implementarea va include validare robusta la citirea CSV-ului.

## 3. Structura propusa a proiectului

Fisiere/directoare care vor fi adaugate dupa aprobare:

- `train_models.py` - linia principala de reantrenare, tuning, selectie si salvare model.
- `forecast_report.py` - generare grafice Plotly si grafice de diagnostic.
- `src/data.py` - incarcare, curatare si validare CSV.
- `src/cv.py` - TimeSeriesCrossValidation / rolling-origin evaluation.
- `src/models.py` - antrenare si prognoza pentru ARIMA, SARIMAX, Exponential Smoothing.
- `src/stability.py` - teste de stabilitate si validari statistice.
- `src/metrics.py` - calcul MAE si agregare rezultate.
- `models/` - modelul final serializat si metadate.
- `reports/` - grafice HTML/PNG si fisiere cu rezultate.
- `reports/metrics.csv` - scoruri CV, scoruri test, stabilitate si model castigator.
- `reports/backtest_predictions.csv` - predictii retroactive one-step-ahead.

## 4. Pregatirea datelor

Pasii de procesare:

1. Citirea celui mai recent CSV disponibil.
2. Parsarea coloanei `Data` in format data calendaristica, cu format asteptat `dd.mm.yyyy`.
3. Curatarea valorii cursului INR/RON si conversia la numeric.
4. Sortarea cronologica.
5. Eliminarea duplicatelor pe data, pastrand ultima observatie.
6. Validarea valorilor lipsa, valorilor negative sau zero si a salturilor anormale.
7. Setarea indexului temporal.
8. Detectarea frecventei seriei:
   - daca datele sunt zile lucratoare, se pastreaza calendarul real;
   - daca exista lipsuri intre zile bancare, se evita interpolarea agresiva;
   - modelele vor fi antrenate pe observatii istorice reale.

Rezultatul va fi o serie temporala curata `y_t`, unde fiecare valoare reprezinta cursul INR/RON pentru o data BNR.

## 5. Impartire train/test si validare temporala

Se va folosi validare incrucisata specifica seriilor temporale, de tip expanding window sau rolling-origin.

Configurare propusa:

- Test final: ultimele aproximativ 2 saptamani de observatii disponibile.
- Validare CV: ferestre temporale succesive doar in ordine cronologica.
- Predictie: one-step-ahead pentru fiecare punct de validare.
- Metrica principala: MAE.

Exemplu conceptual:

- Fold 1: antrenare pe perioada initiala, predictie pentru urmatoarea observatie sau urmatorul bloc scurt.
- Fold 2: extindere fereastra de antrenare, predictie in continuare.
- Se repeta pana la apropierea de perioada finala de test.

Nu se va folosi shuffle.

## 6. Model 1: ARIMA `(p,d,q)`

Hiper-parametri propusi pentru tuning:

- `p`: 0-5
- `d`: 0-2
- `q`: 0-5

Reguli:

- Se testeaza combinatii valide.
- Se ignora combinatiile care nu converg.
- Se penalizeaza modelele instabile.
- Se foloseste MAE mediu pe TimeSeriesCV.
- In caz de performanta apropiata, se prefera modelul mai simplu.

Teste de stabilitate ARIMA:

- convergenta estimarii;
- radacini AR in afara cercului unitate;
- conditii de invertibilitate MA, unde sunt disponibile;
- reziduuri fara autocorelatie semnificativa, verificat prin test Ljung-Box;
- erori MAE fara degradare puternica intre fold-uri.

## 7. Model 2: SARIMAX

Varianta initiala va fi SARIMAX univariata, fara variabile exogene, deoarece datele de intrare disponibile sunt doar cursurile INR/RON.

Hiper-parametri propusi:

- ordin non-sezonier `(p,d,q)`;
- ordin sezonier `(P,D,Q,s)`;
- `s` candidat in functie de frecventa datelor:
  - `5` pentru sezonalitate saptamanala pe zile lucratoare;
  - `7` daca seria este tratata ca zilnica;
  - optional `21` sau `22` pentru aproximare lunara pe zile lucratoare, doar daca exista suficiente observatii.

Grid-ul va fi controlat pentru a evita timp de rulare excesiv.

Teste de stabilitate SARIMAX:

- convergenta;
- stationaritate si invertibilitate;
- parametri sezonieri rezonabili;
- reziduuri fara autocorelatie semnificativa;
- performanta stabila intre fold-uri;
- avertismente statsmodels tratate explicit.

## 8. Model 3: Exponential Smoothing

Configuratii propuse:

- trend: `None`, `add`
- seasonal: `None`, `add`
- seasonal_periods: `5`, `7`, `21/22`, in functie de frecventa si lungimea seriei
- damped_trend: `True`, `False`
- initialization_method: `estimated`

Reguli:

- configuratiile sezoniere se folosesc doar daca exista suficiente date pentru cel putin 2 cicluri sezoniere;
- modelele care esueaza la fit sau produc predictii invalide se elimina;
- selectia se face dupa MAE mediu pe TimeSeriesCV.

Teste de stabilitate Exponential Smoothing:

- parametri de netezire in intervale valide;
- predictii finite si pozitive;
- reziduuri fara pattern evident;
- lipsa degradarii mari de MAE intre fold-uri.

## 9. Selectia modelului final

Pentru fiecare model si fiecare set de hiper-parametri:

1. Se ruleaza TimeSeriesCV.
2. Se calculeaza MAE pe fiecare fold.
3. Se calculeaza MAE mediu si abaterea standard a MAE.
4. Se ruleaza testele de stabilitate.
5. Se marcheaza modelul ca valid sau invalid.

Criteriu de selectie:

- se aleg doar modele stabile;
- dintre modelele stabile, castiga MAE mediu minim;
- daca doua modele au scoruri foarte apropiate, se alege modelul mai simplu si mai robust;
- modelul castigator se reantreneaza pe toate datele disponibile, mai putin perioada folosita pentru raportarea retroactiva, apoi se genereaza predictiile finale.

## 10. Prognoza retroactiva si intervale

Pentru raport:

- istoric afisat: ultimele 2 luni de date disponibile;
- prognoza retroactiva: ultimele aproximativ 2 saptamani;
- predictiile vor fi generate in regim one-step-ahead, fara scurgere de informatie din viitor.

Graficul interactiv Plotly va contine:

- curba istorica reala INR/RON;
- curba predictiei retroactive;
- interval de incredere 95% pentru media prognozata;
- interval de predictie 95% pentru observatia viitoare;
- marcaje vizuale pentru zona de backtest;
- hover cu data, valoare reala, predictie, eroare absoluta si limite de interval.

Pentru ARIMA/SARIMAX:

- intervalele vor fi obtinute din rezultatele modelului statsmodels, acolo unde sunt disponibile.

Pentru Exponential Smoothing:

- intervalele vor fi estimate prin simulare sau bootstrap pe reziduuri, daca implementarea folosita nu ofera direct intervale comparabile.

## 11. Grafice de test si diagnostic

Livrabile vizuale propuse:

- `reports/forecast_interactive.html`
  - grafic Plotly interactiv cu istoric 2 luni si backtest 2 saptamani.
- `reports/mae_by_model.html`
  - comparatie MAE pentru cele mai bune configuratii ARIMA, SARIMAX si Exponential Smoothing.
- `reports/cv_mae_evolution.html`
  - evolutia MAE pe fold-uri.
- `reports/error_histogram.html`
  - histograma erorilor de predictie.
- `reports/residuals_over_time.html`
  - reziduuri in timp pentru modelul castigator.
- `reports/prediction_vs_actual.html`
  - valori reale vs predictii.

Optional, daca este util:

- ACF/PACF pentru reziduuri;
- QQ plot pentru reziduuri;
- tabel HTML cu top N configuratii sortate dupa MAE.

## 12. Linie automata de reantrenare

Comanda propusa dupa implementare:

```bash
python train_models.py --csv bnr_inr.csv
```

Comportament:

1. Citeste CSV-ul cel mai recent.
2. Curata si valideaza seria.
3. Ruleaza tuning pentru ARIMA, SARIMAX si Exponential Smoothing.
4. Ruleaza TimeSeriesCV.
5. Calculeaza MAE.
6. Aplica testele de stabilitate.
7. Selecteaza modelul castigator.
8. Reantreneaza modelul castigator.
9. Salveaza modelul si metadatele.
10. Genereaza predictii retroactive.
11. Genereaza graficele Plotly si rapoartele.

Artifacte salvate:

- `models/best_model.pkl`
- `models/best_model_metadata.json`
- `reports/metrics.csv`
- `reports/backtest_predictions.csv`
- `reports/*.html`

## 13. Dependinte probabile

Dependinte Python ce vor fi verificate/actualizate dupa aprobare:

- `pandas`
- `numpy`
- `statsmodels`
- `scikit-learn`
- `plotly`
- `joblib`

Optional:

- `scipy` pentru teste statistice si distributii;
- `kaleido` doar daca se doreste export PNG static din Plotly.

## 14. Criterii de acceptare

Implementarea este considerata finalizata cand:

- ruleaza o comanda unica de reantrenare;
- toate cele 3 familii de modele sunt tunate prin TimeSeriesCV;
- modelele instabile sunt eliminate sau marcate explicit;
- modelul final este ales dupa MAE si stabilitate;
- exista fisier cu metrici si configuratia castigatoare;
- exista grafic Plotly interactiv cu istoric 2 luni si prognoza retroactiva 2 saptamani;
- graficul include predictie, interval de incredere 95% si interval de predictie 95%;
- exista grafice de diagnostic pentru erori si evolutia MAE;
- codul poate fi rerulat pe un CSV actualizat fara modificari manuale.

## 15. Riscuri si decizii de validat

Riscuri:

- CSV-ul pare sa poata avea randuri cu numar diferit de coloane din cauza campului `Variație`.
- Seria poate avea zile lipsa, deoarece BNR publica doar in zile bancare.
- Intervalele de predictie pentru Exponential Smoothing pot necesita bootstrap pentru comparabilitate.
- SARIMAX poate deveni lent daca grid-ul sezonier este prea mare.

Decizii recomandate:

- folosirea unui grid initial moderat si extinderea lui doar daca timpul de rulare ramane bun;
- raportarea modelului castigator impreuna cu top 5 configuratii;
- pastrarea predictiei one-step-ahead strict cronologica;
- preferarea unui model mai simplu cand MAE este foarte apropiat.

## 16. Urmatorul pas

Dupa aprobarea explicita a planului, se poate implementa codul pentru linia automata de reantrenare si generarea rapoartelor.
