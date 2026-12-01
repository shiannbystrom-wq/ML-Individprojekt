# Flygpassagerarnas nöjdhet – ML-individprojekt

Maskininlärningsanalys av Kaggle-datasetet *Airline Passenger Satisfaction*
(https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction).

**Syfte:** förstå vilka faktorer som skiljer nöjda från neutrala/missnöjda passagerare,
se vilka passagerargrupper som är minst nöjda och ge flygbolaget ett underlag för att
prioritera sina åtgärder.

**Metod:** supervised learning, binär klassificering. EDA, sedan jämförelse av
baslinje (Dummy), logistisk regression, KNN, beslutsträd, random forest och
gradient boosting (HistGradientBoosting, XGBoost, LightGBM) med 5-faldig korsvalidering.
Den bästa modellen väljs utifrån korsvalideringen och utvärderas sedan en gång på testdatan.

**Resultat:** optimerad LightGBM får 96,6 % accuracy, F1 0,961 och ROC AUC 0,996 på testdata.
Viktigast för nöjdheten är wifi ombord, resetyp, kundtyp och online boarding.

## VG-scope
- Hyperparameteroptimering med RandomizedSearchCV (steg 6 i notebooken)
- Permutation importance för att förklara modellen (steg 8)
- Streamlit-app som använder de sparade modellerna (steg 9 och `app.py`)

## Filer
- `airline_satisfaction_analys.ipynb` – hela analysen: EDA, förbearbetning, modeller, utvärdering
- `app.py` – Streamlit-appen
- `data/raw/train.csv`, `data/raw/test.csv` – datan från Kaggle
- `models/` – tränade modeller och resultat som notebooken sparar och appen läser in
- `requirements.txt` – Python-paket
- `.streamlit/config.toml` – färgtema för appen

## Köra projektet
1. Installera paketen (Python 3.12 eller senare):
   ```
   pip install -r requirements.txt
   ```
2. Öppna `airline_satisfaction_analys.ipynb` och kör *Restart & Run All*.
   Det tar några minuter. Notebooken tränar modellerna och sparar dem i `models/`.
3. Starta appen:
   ```
   python -m streamlit run app.py
   ```
   Appen öppnas på http://localhost:8501.

`models/` finns redan med i repot, så appen går att starta direkt utan steg 2.

## Dataläckage
- `test.csv` används bara i steg 7, för att mäta hur bra modellerna är.
- Imputering, skalning och one-hot-kodning ligger i en sklearn-`Pipeline` och anpassas bara på träningsdata (även inom varje fold i korsvalideringen).
- Modellval och hyperparametersökning görs bara på träningsdatan.
