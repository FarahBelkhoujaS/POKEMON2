# Pokémon — primary type classification (full dataset)

End-to-end data science pipeline: public API → EDA/cleaning →
classification → deployed Streamlit dashboard.

**Question**: can we predict a Pokémon's primary type (water, fire,
grass...) from its base stats, species color, generation, and legendary
status?

**Data**: **every** Pokémon resource on the [PokéAPI](https://pokeapi.co/)
(free, well documented, **no API key required**) — 1,351 entries including
alternate forms. The list endpoint is paginated (follows the `next` link
until exhausted), and two extra calls per entry are needed — one to the
detail endpoint for stats, one to the species endpoint for color/generation
— both handled in `fetch_data.py`.

## Structure

```
pokemon-type-classifier-v2/
├── data/
│   ├── raw_data.csv    # output of fetch_data.py (never edited by hand)
│   └── clean_data.csv  # output of notebooks/eda.py
├── notebooks/
│   └── eda.py          # Task 2: EDA + cleaning (script, allowed by the brief)
├── fetch_data.py       # Task 1: paginated fetch from the PokéAPI
├── train_model.py      # Task 3: 3 models, macro metrics, .pkl artifacts
├── app.py              # Task 4: Streamlit dashboard (5 sections)
├── NOTES.md            # Justification of every cleaning decision
├── WRITEUP.md          # One-page project write-up
├── requirements.txt
└── README.md
```

## Setup & run (from the project root)

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python fetch_data.py       # 1. raw data from the API (~10-15 min, ~2,700 calls)
python notebooks/eda.py    # 2. EDA + cleaning
python train_model.py      # 3. training + artifacts
streamlit run app.py       # 4. local dashboard
```

## Deployment

Streamlit Community Cloud: push the repo to GitHub →
https://share.streamlit.io → New app → select the repo, branch `main`,
main file `app.py`. The CSVs and `.pkl` artifacts are committed so the app
loads them directly instead of retraining on every visit.

Live app: **https://pokemon2-syxxgka2h5iutmmyp5vbvu.streamlit.app/**
(verified working in a private browsing window).

## Known limitations

- The 10 rarest types (fewer than 70 rows each) are merged into "other" to
  keep every class learnable — best model reaches 63% accuracy / 0.58
  macro F1. See `WRITEUP.md` for the full discussion and trade-off.
- Classes are imbalanced ("other": 482 rows vs "rock": 83):
  macro-averaged metrics are the reference, not plain accuracy.
