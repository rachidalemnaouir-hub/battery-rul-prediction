# battery-rul-prediction

Pipeline MLOps de bout en bout pour prédire la durée de vie restante (RUL) des batteries lithium-ion : DVC, MLflow, GitHub Actions, Docker, API FastAPI et monitoring du data drift avec Evidently.

## Équipe

* AKTATACH SALMA
* LEMNAOUIR RACHIDA

\## Data

The raw NASA files (B0005, B0006, B0007) are in `data/raw/BatteryAgingData.zip`.

Extract them from the project root:



&#x20;   python -m zipfile -e data/raw/BatteryAgingData.zip data/raw/

