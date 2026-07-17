# Project write-up — Pokémon primary type classification

**Live dashboard**: https://pokemon2-syxxgka2h5iutmmyp5vbvu.streamlit.app/

## Data source and why

I used the **PokéAPI** (https://pokeapi.co/): free, no API key or
registration required, and well documented. The list endpoint is
**paginated** and only returns names and URLs, so the fetch script follows
the `next` link across every page and makes **two extra calls per entry** —
one to the detail endpoint for stats/height/weight, one to the species
endpoint for color, generation, and legendary status. This version fetches
**every Pokémon resource the API exposes** (1,351 entries, including
alternate forms such as Mega Evolutions and regional variants), not just a
subset — reproducible by re-running `fetch_data.py`, though it takes 10-15
minutes because of the ~2,700 API calls involved.

## Key cleaning decisions (details in NOTES.md)

The raw data is clean (0 missing values, 0 duplicates), but every check
stays in the script for safety. The decision that mattered most: **rare
types were merged into "other"**. All 18 original types were kept at
first, but several had very few examples (flying: 13, fairy: 35, ice: 44),
which hurt the model's ability to learn them and capped achievable
accuracy. Merging types with fewer than 70 rows (10 types, 482 rows total)
into "other" kept the 8 best-populated types as their own class — a
genuine multi-class problem, not simplified to 2-3 classes — while giving
the model enough examples per class to actually learn from.
**Feature engineering**: `total_stats` (sum of the 6 base stats) was
added, and `color`/`generation` were one-hot encoded into 19 columns.

One correction from the original notebook: `id` was excluded from the
model's features in `train_model.py`, since it is an arbitrary identifier
that would make live prediction on a new Pokémon meaningless — dropping it
barely changed accuracy, confirming it carried no signal.

## Model comparison

Three models were trained (more than the required minimum of two) on
standardized features with `class_weight="balanced"` where supported, and
evaluated on a stratified 20% test set. Macro-averaged metrics are the
reference given the class imbalance.

| Model                | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|-----------------------|----------|-------------------|-----------------|------------|
| Logistic regression    | 0.358    | 0.372             | 0.398           | 0.361      |
| Random forest           | **0.627**| **0.564**         | **0.629**       | **0.583**  |
| Gradient boosting       | 0.557    | 0.492             | 0.554           | 0.508      |

I would deploy the **random forest**: it wins on every metric by a wide
margin, handles the imbalance well with balanced class weights, and its
`feature_importances_` give an easy way to explain predictions in the
dashboard. All three models clearly beat random guessing (~11% for 9
classes) and the majority-class baseline (~36%, "other").

## One honest limitation and next step

The "other" class is a grab-bag of 10 different original types, so part of
the random forest's accuracy comes from recognizing "not one of the 8 main
types" rather than a genuine elemental signal for those merged types — the
confusion matrix (visible in the dashboard's Model section) shows "other"
absorbing most of the model's mistakes. Keeping all 18 types unmerged only
reached 48% accuracy, confirming that stats/color/generation alone
genuinely struggle to separate the rarer types. The most promising next
step would be pulling additional species-level features (habitat, shape,
egg group) specifically for the types now in "other", to test whether they
can be split back out without losing the accuracy gained here.
