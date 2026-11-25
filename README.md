# Flygpassagerarnas nöjdhet – Streamlit-app

Interaktiv app som visar en maskininlärningsanalys av Kaggle-datasetet
*Airline Passenger Satisfaction*: utforskande analys, jämförelse av sju modeller,
variabelbetydelse och en sida där man kan testa en egen passagerare.

Bästa modell: optimerad LightGBM – 96,6 % accuracy och ROC AUC 0,996 på testdata.

## Filer
- `app.py` – själva appen
- `models/` – tränade modeller och resultat (skapade av notebooken `airline_satisfaction_analys.ipynb`)
- `requirements.txt` – Python-paket som appen behöver
- `.streamlit/config.toml` – färgtema

## Köra lokalt
```
pip install -r requirements.txt
python -m streamlit run app.py
```
