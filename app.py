import streamlit as st
import pickle
import json
import numpy as np
import os
from difflib import get_close_matches
import pandas as pd
import io
from typing import Tuple
import altair as alt

st.set_page_config(
    page_title="Bangalore House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------- Helpers -------------------
def find_file(candidates):
    for p in candidates:
        if p is None:
            continue
        if os.path.exists(p):
            return p
    return None

@st.cache_resource(show_spinner=False)
def load_model_and_columns() -> Tuple[object, list, str, str]:
    model_candidates = [
        "banglore_home_prices_model.pickle",
        os.path.join("model", "banglore_home_prices_model.pickle"),
        os.path.join("models", "banglore_home_prices_model.pickle"),
    ]
    model_path = find_file(model_candidates)
    if model_path is None:
        raise FileNotFoundError("Model file not found. Checked:\n" + "\n".join(model_candidates))

    cols_candidates = [
        "columns.json",
        os.path.join("model", "columns.json"),
        os.path.join("models", "columns.json"),
    ]
    cols_path = find_file(cols_candidates)
    if cols_path is None:
        raise FileNotFoundError("columns.json not found. Checked:\n" + "\n".join(cols_candidates))

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    with open(cols_path, "r", encoding="utf-8") as f:
        j = json.load(f)
        if isinstance(j, dict) and "data_columns" in j:
            data_columns = j["data_columns"]
        elif isinstance(j, list):
            data_columns = j
        else:
            raise ValueError("columns.json format not recognized. Expect 'data_columns' key or a list.")

    return model, data_columns, model_path, cols_path

def make_feature_vector(data_columns, sqft, bath, bhk, location):
    x = np.zeros(len(data_columns))
    # assume first three are sqft, bath, bhk (same as original)
    x[0] = sqft
    x[1] = bath
    x[2] = bhk
    if location is None:
        return x
    lowered = [c.lower() for c in data_columns]
    try:
        loc_index = lowered.index(location.lower())
    except ValueError:
        loc_index = -1
    if loc_index >= 0:
        x[loc_index] = 1
    return x

def fuzzy_match_location(loc_query, all_locations, n=6):
    if not loc_query:
        return []
    lowered = [l.lower() for l in all_locations]
    matches = get_close_matches(loc_query.lower(), lowered, n=n, cutoff=0.4)
    result = []
    for m in matches:
        idx = lowered.index(m)
        result.append(all_locations[idx])
    return result

def download_df_as_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")

# ------------------- Load -------------------
try:
    model, data_columns, model_path_loaded, cols_path_loaded = load_model_and_columns()
except Exception as e:
    st.error(f"Failed to load model/columns: {e}")
    st.stop()

locations = data_columns[3:] if len(data_columns) > 3 else []

# ------------------- Sidebar -------------------
st.sidebar.image("https://static.streamlit.io/examples/dice.jpg", width=180)  # optional visual
st.sidebar.title("Controls")
st.sidebar.markdown("Quick presets:")
if st.sidebar.button("Example: Indiranagar"):
    preset = {"sqft":1200, "bhk":2, "bath":2, "loc":"indiranagar"}
else:
    preset = None

sqft = st.sidebar.number_input("Square Footage", min_value=200, max_value=20000,
                               value=1000 if not preset else preset["sqft"], step=50)
bhk = st.sidebar.number_input("Bedrooms (BHK)", min_value=1, max_value=10,
                              value=2 if not preset else preset["bhk"])
bath = st.sidebar.number_input("Bathrooms", min_value=1, max_value=10,
                               value=2 if not preset else preset["bath"])

st.sidebar.markdown("---")
st.sidebar.markdown("Batch / File options")
uploaded_file = st.sidebar.file_uploader("Upload CSV for batch predict", type=["csv"])
help_text = st.sidebar.checkbox("Show help & tips", value=False)
st.sidebar.markdown("---")
st.sidebar.caption(f"Model: {os.path.basename(model_path_loaded)}")
st.sidebar.caption(f"Columns: {os.path.basename(cols_path_loaded)}")

# ------------------- Main layout: header + two columns -------------------
header_col1, header_col2 = st.columns([3,2])
with header_col1:
    st.title("Bangalore House Price Predictor 🏠")
    st.markdown("Interactive — single or batch predictions, charts, map view, and explanations.")

with header_col2:
    st.markdown("**Session KPIs**")
    if "history" not in st.session_state:
        st.session_state.history = []
    hist = st.session_state.history
    last_price = hist[-1]["predicted_price_lakhs"] if hist else None
    avg_price = round(pd.DataFrame(hist).predicted_price_lakhs.mean(),2) if hist else None
    st.metric("Last predicted (Lakhs)", f"₹{last_price:,.2f}" if last_price is not None else "—")
    st.metric("Avg predicted (Lakhs)", f"₹{avg_price:,.2f}" if avg_price is not None else "—")

# ------------------- interactive location search -------------------
st.markdown("### Single prediction")
loc_query = st.text_input("Type location (partial name allowed)", value="", placeholder="eg: koramangala")
suggestions = fuzzy_match_location(loc_query, locations, n=8) if loc_query else []
colA, colB = st.columns([3,1])
with colA:
    if suggestions:
        chosen = st.selectbox("Suggestions (click one) — or keep typing", ["— pick a suggestion —"] + suggestions)
        location_selected = (chosen if chosen and chosen != "— pick a suggestion —" else None)
    else:
        location_selected = st.selectbox("Select location from list (or type above to search)", [""] + locations)
        if isinstance(location_selected, str) and location_selected.strip() == "":
            location_selected = None

with colB:
    if st.button("Reset history"):
        st.session_state.history = []
        st.experimental_rerun()

# allow preset override
if preset:
    location_selected = preset["loc"]

predict_btn = st.button("Predict Price")

# ------------------- Prediction logic -------------------
if predict_btn:
    with st.spinner("Predicting..."):
        try:
            x = make_feature_vector(data_columns, sqft, bath, bhk, location_selected)
            pred = model.predict([x])[0]
            pred_rounded = round(float(pred), 2)
            st.success(f"Predicted Price: ₹{pred_rounded:,.2f} Lakhs")
            price_per_sqft = (pred_rounded * 100000) / max(1, sqft)
            st.info(f"Price per sq.ft: ₹{price_per_sqft:,.2f}")
            if price_per_sqft < 3000:
                st.markdown("💡 **Price Analysis**: This property seems to be priced below market average.")
            elif price_per_sqft > 8000:
                st.markdown("💡 **Price Analysis**: This property is in the luxury segment.")
            # push history
            st.session_state.history.append({
                "location": location_selected or "unknown",
                "sqft": sqft,
                "bhk": bhk,
                "bath": bath,
                "predicted_price_lakhs": pred_rounded,
                "price_per_sqft": round(price_per_sqft, 2)
            })
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ------------------- Batch predict if CSV uploaded -------------------
st.markdown("---")
st.header("Batch predictions & visualisations")

if uploaded_file is not None:
    try:
        df_in = pd.read_csv(uploaded_file)
        st.markdown("**Preview uploaded data**")
        st.dataframe(df_in.head())

        # check required minimal columns (sqft,bhk,bath) exist in CSV — allow multiple name variants
        # we'll attempt to find columns by best guess
        col_names_lower = [c.lower() for c in df_in.columns]
        def find_col(possible):
            for p in possible:
                if p in col_names_lower:
                    return df_in.columns[col_names_lower.index(p)]
            return None

        sqft_col = find_col(["sqft","area","size","square_feet","builtup"])
        bhk_col = find_col(["bhk","bedrooms","beds","bedroom"])
        bath_col = find_col(["bath","bathroom","baths"])
        lat_col = find_col(["lat","latitude"])
        lon_col = find_col(["lon","lng","longitude"])

        if sqft_col and bhk_col and bath_col:
            st.success("Found required columns for prediction.")
            # build X for each row
            preds = []
            for _, row in df_in.iterrows():
                sqft_v = float(row[sqft_col])
                bhk_v = int(row[bhk_col])
                bath_v = int(row[bath_col])
                loc_v = None
                # attempt to use a 'location' column if present
                if find_col(["location","area","locality","place"]):
                    loc_colname = find_col(["location","area","locality","place"])
                    loc_v = str(row[loc_colname]) if pd.notna(row[loc_colname]) else None

                x = make_feature_vector(data_columns, sqft_v, bath_v, bhk_v, loc_v)
                try:
                    p = model.predict([x])[0]
                except Exception:
                    p = None
                preds.append(round(float(p),2) if p is not None else None)

            df_out = df_in.copy()
            df_out["predicted_price_lakhs"] = preds
            st.markdown("### Batch predictions (first 10 rows)")
            st.dataframe(df_out.head(10))

            # allow download
            csv_bytes = download_df_as_csv_bytes(df_out)
            st.download_button("Download predictions CSV", data=csv_bytes, file_name="batch_predictions.csv", mime="text/csv")

            # Charts from batch results
            if df_out["predicted_price_lakhs"].notna().sum() > 0:
                # histogram
                chart = alt.Chart(df_out[df_out["predicted_price_lakhs"].notna()]).mark_bar().encode(
                    x=alt.X("predicted_price_lakhs:Q", bin=alt.Bin(maxbins=40)),
                    y='count()'
                ).properties(title="Distribution of predicted prices (Lakhs)")
                st.altair_chart(chart, use_container_width=True)

                # scatter price vs sqft
                if sqft_col:
                    scatter = alt.Chart(df_out[df_out["predicted_price_lakhs"].notna()]).mark_circle(size=60).encode(
                        x=alt.X(f"{sqft_col}:Q"),
                        y=alt.Y("predicted_price_lakhs:Q"),
                        tooltip=list(df_out.columns)
                    ).properties(title="Predicted price vs sqft")
                    st.altair_chart(scatter, use_container_width=True)

            # map view if lat/lon present
            if lat_col and lon_col:
                st.markdown("### Map view")
                map_df = df_out[[df_out.columns[ col_names_lower.index(lat_col.lower()) ],
                                 df_out.columns[ col_names_lower.index(lon_col.lower()) ],
                                 "predicted_price_lakhs"]].dropna()
                # rename to lat/lon if necessary
                map_df = map_df.rename(columns={map_df.columns[0]:"lat", map_df.columns[1]:"lon"})
                st.map(map_df.rename(columns={"lat":"latitude","lon":"longitude"}))

        else:
            st.error("Uploaded CSV could not be used: missing columns. Make sure it contains sqft/area, bhk/bedrooms and bath/bathroom columns. You can also include 'location' for location-aware predictions.")
    except Exception as e:
        st.error(f"Failed to process uploaded file: {e}")

# ------------------- Show history and charts -------------------
st.markdown("---")
st.subheader("Session prediction history & charts")
if st.session_state.history:
    df_hist = pd.DataFrame(st.session_state.history)
    st.dataframe(df_hist)

    # simple charts
    hist_chart = alt.Chart(df_hist).mark_bar().encode(
        x=alt.X("predicted_price_lakhs:Q", bin=alt.Bin(maxbins=30)),
        y='count()'
    ).properties(title="Session: predicted price distribution")
    st.altair_chart(hist_chart, use_container_width=True)

    scatter = alt.Chart(df_hist).mark_circle(size=60).encode(
        x="sqft:Q",
        y="predicted_price_lakhs:Q",
        tooltip=["location","sqft","bhk","bath","predicted_price_lakhs"]
    ).properties(title="Session predictions: Price vs Sqft")
    st.altair_chart(scatter, use_container_width=True)

    # allow download of session history
    st.download_button("Download session history CSV", data=download_df_as_csv_bytes(df_hist), file_name="session_history.csv", mime="text/csv")
else:
    st.info("No predictions yet in this session. Use the single form or upload a CSV.")

# ------------------- Explanations (optional via SHAP) -------------------
st.markdown("---")
st.subheader("Explain a prediction (optional)")
st.markdown("If you have `shap` installed, enable explanation to compute a per-feature break-down for the last prediction. This can be slow for big models.")

explain = st.checkbox("Enable SHAP explanation (requires shap installed)")

if explain:
    try:
        import shap
        if not st.session_state.history:
            st.info("No prediction in session to explain — make a prediction first.")
        else:
            last = st.session_state.history[-1]
            xvec = make_feature_vector(data_columns, last["sqft"], last["bath"], last["bhk"], last["location"])
            # create a small background sample for KernelExplainer if needed — here we use zeros fallback
            background = np.zeros((50, len(data_columns)))
            explainer = shap.Explainer(model.predict, background) if hasattr(shap, "Explainer") else shap.KernelExplainer(model.predict, background)
            shap_values = explainer(xvec.reshape(1, -1))
            st.write("SHAP values:")
            st.pyplot(shap.plots._waterfall.waterfall_legacy(shap_values[0], show=False))
    except Exception as e:
        st.error("SHAP explanation failed: " + str(e) + "\nInstall shap with `pip install shap` to enable this feature.")

# ------------------- Footer -------------------
st.markdown("---")
if help_text:
    st.info(
        """
        **Tips:**  
        - Use the sidebar to upload CSVs for batch predictions.  
        - CSV should include columns for sqft/area, bhk/bedrooms, and bath/bathroom (case-insensitive).  
        - Include 'location' column if available to let the model use one-hot location features.  
        - For map view include lat & lon (or latitude & longitude).  
        - If you see sklearn version warnings, consider re-saving the model in the same scikit-learn environment used for prediction.
        """
    )

st.caption("Built with ❤️ using Streamlit — interactive features added (batch, charts, map, explanations).")
