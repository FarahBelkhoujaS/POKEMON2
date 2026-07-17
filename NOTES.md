# Cleaning notes (Task 2) — decisions and justifications

> Raw data: 1,351 Pokémon (every resource on the PokéAPI, including
> alternate forms), 15 columns. After cleaning: **1,351 rows, 9 classes,
> 33 columns** (0 rows removed, 10 rare types merged, `color`/`generation`
> one-hot encoded). Each step below matches a numbered section of
> `notebooks/eda.py`.

## Missing target (3.1)
- **Decision**: drop rows without `primary_type` — **0 rows affected**.
- **Why**: a classifier cannot be trained or evaluated without a label.

## Duplicates (3.2)
- **Decision**: `drop_duplicates()` on the full row — **0 rows affected**.
- **Why**: fetching every page of the paginated list endpoint could, in
  theory, hit the same Pokémon twice on an API hiccup; the check is kept
  as a safety net even though it found nothing here.

## Missing feature values (3.3)
- **Decision**: impute every numeric column with the **median** if
  missing — **0 values affected**.
- **Why**: the median is robust to the skewed distributions of height and
  weight (a handful of giant Pokémon pull the mean up).

## Outliers (3.4)
- **Decision**: investigated with the IQR method on `weight` — **174 rows
  flagged, 0 removed**.
- **Why**: the flagged rows are Golem, Onix, Gyarados, Lapras… legitimately
  heavy Pokémon, not data-entry errors. Weight is genuine signal (several
  rock/water/steel types are heavy), so removing these rows would delete
  useful information rather than fix a mistake.

## Rare classes (3.5)
- **Decision**: types with **fewer than 70 examples** (dark, fighting,
  dragon, ghost, poison, steel, ground, ice, fairy, flying — 482 rows
  total) merged into **"other"**. 18 classes → **9 final classes** (water:
  160, normal: 139, grass: 122, electric: 100, bug: 95, psychic: 86,
  fire: 84, rock: 83, other: 482).
- **Why**: a model cannot learn a pattern reliably from a handful of
  examples, and very small classes (13-63 rows) hurt achievable accuracy
  without adding much learnable signal. A threshold of 70 keeps the 8
  best-populated real types as their own class and groups the long tail
  into "other" — the problem stays genuinely multi-class (not reduced to
  2-3 classes) while every class now has enough rows to actually be
  learnable. This raised the best model's test accuracy from 0.48 (all 18
  classes) to 0.63.

## Dropped column (3.6)
- **Decision**: drop `name`.
- **Why**: it is a unique identifier, not a predictive feature.

## Feature engineering (3.7)
- **Decision**: add `total_stats` = `hp + attack + defense +
  special_attack + special_defense + speed`.
- **Why**: a Pokémon's overall "power level" is a common derived feature
  that can carry information the individual stats don't capture alone
  (e.g. legendary Pokémon tend to have a much higher total).

## Categorical encoding (3.8)
- **Decision**: **one-hot encode** `color` (10 categories) and
  `generation` (9 categories) into 19 dummy columns. The target
  (`primary_type`) is NOT encoded here — it gets its own `LabelEncoder` in
  Task 3, as required.
- **Why**: neither `color` nor `generation` has a natural order, so
  one-hot encoding is the appropriate choice (vs. label encoding, which
  would wrongly imply an ordering).

## Feature list correction (Task 3)
- **Decision**: `id` is excluded from the model's feature list in
  `train_model.py`, even though the notebook's original
  `[col for col in df.columns if col != TARGET]` line included it.
- **Why**: `id` is an arbitrary row identifier with no real predictive
  meaning, and keeping it would make the dashboard's live-prediction
  section meaningless (there is no sensible "id" to type in for a new,
  imaginary Pokémon). Excluding it barely changed accuracy, confirming it
  carried no real signal.

## Class weighting (Task 3)
- **Decision**: `class_weight="balanced"` on both the logistic regression
  and the random forest.
- **Why**: even after merging rare types, "other" (482 rows) is still much
  bigger than the smallest kept class (rock, 83 rows); balanced weights
  stop the loss from being dominated by "other".
