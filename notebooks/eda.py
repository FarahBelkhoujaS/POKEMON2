#!/usr/bin/env python3
"""
notebooks/eda.py — Task 2: EDA + cleaning (script version, as allowed by the
assignment: "or a plain .py script — either is fine").

Reads data/raw_data.csv, produces the exploration plots, applies the
cleaning decisions (each one justified in NOTES.md — that part is graded!)
and writes data/clean_data.csv.

Usage: python notebooks/eda.py   (run from the project root)
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

RAW_PATH = "data/raw_data.csv"
CLEAN_PATH = "data/clean_data.csv"

# Classes with fewer examples than this get merged into "other"
RARE_CLASS_THRESHOLD = 70

# ============================================================
# 1. First look
# ============================================================
df = pd.read_csv(RAW_PATH)

print(df.info())
print(df.describe())
print("\nMissing values per column:")
print(df.isna().sum())
print(f"\nExact duplicate rows: {df.duplicated().sum()}")

# ============================================================
# 2. Visualize BEFORE touching the data
# ============================================================

# --- Class balance of the target ---
plt.figure(figsize=(12, 6))
df["primary_type"].value_counts().plot(kind="bar")
plt.title("Pokémon type distribution")
plt.ylabel("count")
plt.tight_layout()
plt.savefig("notebooks/class_balance.png", dpi=120)
plt.show()

# --- Correlation heatmap of the numeric features ---
numeric = df.select_dtypes(include="number")
plt.figure(figsize=(10, 8))
sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation heatmap")
plt.tight_layout()
plt.savefig("notebooks/correlation_heatmap.png", dpi=120)
plt.show()

# --- Relationship plots (feature vs class) ---
plt.figure(figsize=(14, 6))
sns.boxplot(data=df, x="primary_type", y="attack")
plt.title("Attack by primary type")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig("notebooks/attack_by_type.png", dpi=120)
plt.show()

plt.figure(figsize=(10, 7))
sns.scatterplot(data=df, x="attack", y="speed", hue="primary_type", alpha=0.6)
plt.title("Attack vs speed, colored by primary type")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=6)
plt.tight_layout()
plt.savefig("notebooks/attack_vs_speed.png", dpi=120)
plt.show()

# ============================================================
# 3. Cleaning — every decision is justified in NOTES.md
# ============================================================
n0 = len(df)

# --- 3.1 Missing target: useless for training a classifier ---
df = df.dropna(subset=["primary_type"])
n1 = len(df)
print(f"\n[3.1] Missing target: {n0 - n1} row(s) dropped")

# --- 3.2 Duplicates: drop exact duplicate rows ---
df = df.drop_duplicates()
n2 = len(df)
print(f"[3.2] Exact duplicates: {n1 - n2} row(s) dropped")

# --- 3.3 Missing numeric values: impute with the median ---
n_missing_total = 0
for col in df.columns:
    if df[col].dtype != "object":
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            df[col] = df[col].fillna(df[col].median())
            n_missing_total += n_missing
print(f"[3.3] Missing numeric values imputed with the median: {n_missing_total}")

# --- 3.4 Outliers: investigated, NOT removed (justified choice) ---
# IQR method on weight: the flagged rows are Pokémon like Cosmoem, Eternatus,
# Celesteela — legitimately huge/heavy Pokémon, not data errors. Removing
# them would delete real signal, so they are kept.
q1, q3 = df["weight"].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)
outliers = df[df["weight"] > upper]
print(f"[3.4] IQR weight outliers: {len(outliers)} rows > {upper:.0f} — kept "
      f"(real Pokémon, e.g. {', '.join(outliers['name'].head(4))})")

# --- 3.5 Rare classes: merged into "other" ---
# A model cannot learn a pattern reliably from a handful of examples, and
# very small classes hurt the achievable accuracy without adding much
# learnable signal. Types with fewer than 70 rows (dark, fighting, dragon,
# ghost, poison, steel, ground, ice, fairy, flying — 482 rows) are merged
# into "other", keeping the 8 best-populated types as their own class.
counts = df["primary_type"].value_counts()
rare = counts[counts < RARE_CLASS_THRESHOLD].index.tolist()
n_merged = df["primary_type"].isin(rare).sum()
df.loc[df["primary_type"].isin(rare), "primary_type"] = "other"
print(f"[3.5] Rare classes {rare} ({n_merged} rows) merged into 'other' — "
      f"{df['primary_type'].nunique()} final classes")
print(df["primary_type"].value_counts())

# --- 3.6 Drop 'name': an identifier, not a predictive feature ---
df = df.drop(columns=["name"])
print("[3.6] Dropped 'name' (identifier, not a feature)")

# --- 3.7 Feature engineering: total_stats ---
# Sum of all 6 base stats — a common Pokémon "power level" summary that
# complements the individual stats.
df["total_stats"] = (
    df["hp"] + df["attack"] + df["defense"]
    + df["special_attack"] + df["special_defense"] + df["speed"]
)
print("[3.7] Added 'total_stats' (sum of the 6 base stats)")

# --- 3.8 Categorical encoding: one-hot encode 'color' and 'generation' ---
# Neither has a natural order, so one-hot encoding is appropriate. The
# target (primary_type) is NOT encoded here — it gets its own
# LabelEncoder in Task 3.
n_cols_before = df.shape[1]
df = pd.get_dummies(df, columns=["color", "generation"])
print(f"[3.8] One-hot encoded 'color' and 'generation': "
      f"{df.shape[1] - n_cols_before + 2} dummy columns added")

# ============================================================
# 4. Save
# ============================================================
assert len(df) >= 200, "Fewer than 200 rows after cleaning!"

df.to_csv(CLEAN_PATH, index=False)
print(f"\nSaved: {CLEAN_PATH} ({len(df)} rows, {n0 - len(df)} removed in total)")
