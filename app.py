"""
app.py — Task 4: Streamlit dashboard.

5 sections, navigable from the sidebar:
  1. Home          — title, description, headline metrics
  2. Data          — raw vs cleaned preview, cleaning stats
  3. Exploration   — interactive Plotly charts + sidebar filter
  4. Model         — model comparison, confusion matrix, feature importance
  5. Prediction    — input widgets + live prediction

Local test: streamlit run app.py
"""
import json

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Pokémon type classifier", layout="wide")


# ---------------------------------------------------------------- loading
@st.cache_data
def load_data():
    raw = pd.read_csv("data/raw_data.csv")
    clean = pd.read_csv("data/clean_data.csv")
    return raw, clean


@st.cache_resource
def load_model_artifacts():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    le = joblib.load("label_encoder.pkl")
    with open("model_metrics.json") as f:
        metrics = json.load(f)
    return model, scaler, le, metrics


raw_df, clean_df = load_data()
model, scaler, le, metrics = load_model_artifacts()

# color / generation categories, recovered from the one-hot columns that
# eda.py produced, so the Prediction section can offer dropdowns instead
# of one 0/1 widget per dummy column
COLOR_CATEGORIES = sorted(
    c.removeprefix("color_") for c in clean_df.columns if c.startswith("color_")
)
GENERATION_CATEGORIES = sorted(
    c.removeprefix("generation_") for c in clean_df.columns
    if c.startswith("generation_")
)
NUMERIC_FEATURES = ["height", "weight", "hp", "attack", "defense",
                     "special_attack", "special_defense", "speed",
                     "number_of_types", "total_stats"]

# ---------------------------------------------------------------- navigation
section = st.sidebar.radio(
    "Navigation",
    ["Home", "Data", "Exploration", "Model", "Prediction"],
)

# ---------------------------------------------------------------- 1. home
if section == "Home":
    st.title("Pokémon — predicting the primary type from base stats")
    st.markdown(
        "Can we guess a Pokémon's primary type (water, fire, grass...) from "
        "its base stats, species color, and generation? Data: **every** "
        "Pokémon resource on the [PokéAPI](https://pokeapi.co/) (free, no "
        "API key), fetched with `fetch_data.py`."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Pokémon", len(clean_df))
    c2.metric("Classes", len(le.classes_))
    c3.metric("Best model", metrics["best_model"])
    best_acc = metrics["all_model_results"][metrics["best_model"]]["accuracy"]
    best_f1 = metrics["all_model_results"][metrics["best_model"]]["f1_macro"]
    st.caption(
        f"Best model reaches {best_acc:.0%} accuracy / {best_f1:.0%} macro F1 "
        "on the held-out test set. Every original type is kept (no "
        "simplified 'other' bucket), which makes this a genuinely hard "
        "18-class problem — see `WRITEUP.md` for a full discussion."
    )

# ---------------------------------------------------------------- 2. data
elif section == "Data":
    st.header("Raw vs cleaned data")
    tab_raw, tab_clean = st.tabs(["Raw", "Cleaned"])
    with tab_raw:
        st.write(f"{raw_df.shape[0]} rows × {raw_df.shape[1]} columns")
        st.dataframe(raw_df.head(50))
    with tab_clean:
        st.write(f"{clean_df.shape[0]} rows × {clean_df.shape[1]} columns")
        st.dataframe(clean_df.head(50))

    st.subheader("Missing values before vs after cleaning")
    common_cols = [c for c in raw_df.columns if c in clean_df.columns]
    na_compare = pd.DataFrame({
        "raw": raw_df[common_cols].isna().sum(),
        "cleaned": clean_df[common_cols].isna().sum(),
    })
    st.dataframe(na_compare)
    st.markdown(
        "Main cleaning steps: duplicates dropped, missing numeric values "
        "imputed with the median, `name` dropped (identifier, not a "
        "feature), `total_stats` engineered, and `color`/`generation` "
        "one-hot encoded. Full reasoning in `NOTES.md`."
    )

# ---------------------------------------------------------------- 3. EDA
elif section == "Exploration":
    st.header("Exploration")
    # Sidebar filter that updates every chart live
    all_types = sorted(clean_df["primary_type"].unique().tolist())
    types_selected = st.sidebar.multiselect(
        "Primary types", all_types, default=all_types,
    )
    filtered = clean_df[clean_df["primary_type"].isin(types_selected)]

    st.plotly_chart(
        px.histogram(filtered, x="primary_type", title="Class balance"),
        use_container_width=True,
    )

    st.plotly_chart(
        px.imshow(filtered[NUMERIC_FEATURES].corr(), text_auto=".2f",
                  title="Correlation heatmap (numeric features)"),
        use_container_width=True,
    )

    st.plotly_chart(
        px.scatter(filtered, x="attack", y="speed", color="primary_type",
                   title="Attack vs speed, colored by primary type"),
        use_container_width=True,
    )

# ---------------------------------------------------------------- 4. model
elif section == "Model":
    st.header("Model performance")
    st.dataframe(pd.DataFrame(metrics["all_model_results"]).T)
    st.caption(
        "Macro-averaged metrics are the primary comparison: classes are "
        "imbalanced (some types have fewer than 20 Pokémon), so plain "
        "accuracy would be dominated by the big classes."
    )

    st.subheader(f"Confusion matrix — {metrics['best_model']}")
    st.plotly_chart(
        px.imshow(
            metrics["confusion_matrix"],
            x=metrics["class_labels"], y=metrics["class_labels"],
            text_auto=True, labels=dict(x="Predicted", y="Actual"),
        ),
        use_container_width=True,
    )

    st.subheader("Feature importance (top 15)")
    imp = pd.Series(metrics["feature_importance"]).sort_values().tail(15)
    st.plotly_chart(px.bar(imp, orientation="h"), use_container_width=True)

# ---------------------------------------------------------------- 5. prediction
elif section == "Prediction":
    st.header("Live prediction")
    st.markdown("Set the stats of an imaginary Pokémon and predict its type.")

    inputs = {}
    cols = st.columns(3)
    for i, feat in enumerate(NUMERIC_FEATURES):
        lo = int(clean_df[feat].min())
        hi = int(clean_df[feat].max())
        default = int(clean_df[feat].median())
        inputs[feat] = cols[i % 3].number_input(
            feat, min_value=lo, max_value=hi, value=default
        )

    c1, c2 = st.columns(2)
    color_choice = c1.selectbox("Species color", COLOR_CATEGORIES)
    generation_choice = c2.selectbox("Generation", GENERATION_CATEGORIES)
    is_legendary = st.checkbox("Legendary Pokémon", value=False)

    if st.button("Predict"):
        row = dict(inputs)
        row["is_legendary"] = int(is_legendary)
        for cat in COLOR_CATEGORIES:
            row[f"color_{cat}"] = 1 if cat == color_choice else 0
        for cat in GENERATION_CATEGORIES:
            row[f"generation_{cat}"] = 1 if cat == generation_choice else 0

        # Build a 1-row frame in the exact feature order used for training
        X_new = pd.DataFrame([[row[f] for f in metrics["features"]]],
                             columns=metrics["features"])
        X_new_scaled = scaler.transform(X_new)
        pred = model.predict(X_new_scaled)[0]
        st.success(f"Predicted primary type: **{le.inverse_transform([pred])[0]}**")

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_new_scaled)[0]
            proba_s = pd.Series(proba, index=le.classes_).sort_values().tail(10)
            st.plotly_chart(
                px.bar(proba_s, orientation="h",
                       labels={"value": "probability", "index": "type"},
                       title="Top 10 class probabilities"),
                use_container_width=True,
            )

# ---------------------------------------------------------------- footer
st.sidebar.markdown("---")
st.sidebar.caption(
    "Data: PokéAPI (pokeapi.co) · Last updated: July 2026"
)
