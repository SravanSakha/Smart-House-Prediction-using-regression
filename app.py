
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SmartHouse | Price Prediction",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #f5f6f8;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Navigation header */

.navbar {
    background: #172b4d;
    padding: 18px 28px;
    border-radius: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 35px;
}

.brand {
    color: white;
    font-family: 'Playfair Display', serif;
    font-size: 27px;
    font-weight: 700;
}

.brand span {
    color: #e5ae52;
}

/* Page heading */

.page-heading {
    font-family: 'Playfair Display', serif;
    color: #172b4d;
    font-size: 34px;
    font-weight: 700;
    margin-bottom: 3px;
}

.subtitle {
    color: #667085;
    font-size: 15px;
    margin-bottom: 22px;
}

/* Form card */

.form-card {
    background: white;
    border: 1px solid #e0e4ea;
    border-radius: 13px;
    padding: 24px;
    margin-bottom: 20px;
}

.section-heading {
    color: #172b4d;
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 15px;
}

/* Input labels */

label {
    color: #344054 !important;
    font-weight: 500 !important;
}

/* Input fields */

div[data-baseweb="input"] input {
    background: white !important;
}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    border-radius: 7px !important;
    border-color: #d0d5dd !important;
}

/* Buttons */

.stButton > button,
.stFormSubmitButton > button {
    background: #203d63 !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    min-height: 46px;
    font-weight: 600 !important;
    width: 100%;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #172b4d !important;
    border: none !important;
}

/* Prediction result */

.result-card {
    background: #203d63;
    border: 2px solid #e5ae52;
    border-radius: 13px;
    padding: 28px;
    color: white;
    margin-top: 35px;
}

.result-label {
    font-size: 14px;
    color: #e6eaf0;
}

.result-price {
    color: #e5ae52;
    font-family: 'Playfair Display', serif;
    font-size: 35px;
    font-weight: 700;
    margin: 8px 0;
}

.result-note {
    color: #d8e0ec;
    font-size: 13px;
    margin-top: 16px;
    line-height: 1.6;
}

.result-divider {
    border-top: 1px solid #526783;
    margin: 20px 0;
}

.result-row {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    margin: 13px 0;
    font-size: 14px;
    color: white;
}

/* Metrics */

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e0e4ea;
    border-radius: 10px;
    padding: 16px;
}

/* Tabs */

button[data-baseweb="tab"] {
    font-weight: 600;
    color: #344054;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #203d63;
}

/* Footer */

.footer {
    text-align: center;
    color: #98a2b3;
    font-size: 12px;
    padding-top: 35px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="navbar">
    <div class="brand">Smart<span>House</span></div>
    <div style="color:white;font-size:14px;">
        California Housing Price Prediction
    </div>
</div>

<div class="page-heading">Predict house price</div>
<div class="subtitle">
    Enter the property details to estimate its market value.
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("housing.csv")


# --------------------------------------------------
# TRAIN MODELS
# --------------------------------------------------

@st.cache_resource
def train_models(data):

    data = data.drop_duplicates().copy()

    required = {
        "longitude", "latitude", "housing_median_age",
        "total_rooms", "total_bedrooms", "population",
        "households", "median_income", "ocean_proximity",
        "median_house_value"
    }

    missing = required.difference(data.columns)

    if missing:
        raise ValueError(
            "housing.csv is missing columns: "
            + ", ".join(sorted(missing))
        )

    X = data.drop(columns=["median_house_value"])
    y = data["median_house_value"]

    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    simple_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regression", LinearRegression())
    ])

    simple_model.fit(X_train[["median_income"]], y_train)
    simple_pred = simple_model.predict(
        X_test[["median_income"]]
    )

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    multiple_model = Pipeline([
        ("preprocessor", preprocessor),
        ("regression", LinearRegression())
    ])

    multiple_model.fit(X_train, y_train)
    multiple_pred = multiple_model.predict(X_test)

    poly_income = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("poly", PolynomialFeatures(
            degree=2, include_bias=False
        ))
    ])

    other_numeric = [
        c for c in numeric_features
        if c != "median_income"
    ]

    poly_preprocessor = ColumnTransformer([
        ("income", poly_income, ["median_income"]),
        ("num", numeric_transformer, other_numeric),
        ("cat", categorical_transformer, categorical_features)
    ])

    polynomial_model = Pipeline([
        ("preprocessor", poly_preprocessor),
        ("regression", LinearRegression())
    ])

    polynomial_model.fit(X_train, y_train)
    poly_pred = polynomial_model.predict(X_test)

    models = {
        "Simple Linear Regression": (simple_model, simple_pred),
        "Multiple Linear Regression": (multiple_model, multiple_pred),
        "Polynomial Regression": (polynomial_model, poly_pred)
    }

    rows = []

    for name, (_, pred) in models.items():

        mse = mean_squared_error(y_test, pred)

        rows.append({
            "Model": name,
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "MAE": mean_absolute_error(y_test, pred),
            "R2 Score": r2_score(y_test, pred)
        })

    metrics = pd.DataFrame(rows)

    best_name = metrics.loc[
        metrics["MSE"].idxmin(), "Model"
    ]

    return data, models, metrics, best_name


# --------------------------------------------------
# LOAD AND HANDLE ERRORS
# --------------------------------------------------

try:
    data = load_data()
    data, models, metrics, best_model_name = train_models(data)

except FileNotFoundError:
    st.error("Dataset not found. Please upload housing.csv.")
    st.stop()

except Exception as exc:
    st.error(f"Could not load or train models: {exc}")
    st.stop()


# --------------------------------------------------
# NAVIGATION TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "⌂  Predict Price",
    "▥  Model Comparison",
    "▤  About Dataset"
])


# --------------------------------------------------
# TAB 1: PREDICTION
# --------------------------------------------------

with tab1:

    left, right = st.columns([1.25, 0.75], gap="large")

    with left:

        st.markdown(
            '<div class="section-heading">Property details</div>',
            unsafe_allow_html=True
        )

        with st.form("prediction_form"):

            st.markdown("**Location details**")

            c1, c2 = st.columns(2)

            with c1:
                longitude = st.number_input(
                    "Longitude",
                    min_value=-125.0,
                    max_value=-113.0,
                    value=-122.23,
                    step=0.01
                )

            with c2:
                latitude = st.number_input(
                    "Latitude",
                    min_value=32.0,
                    max_value=42.0,
                    value=37.88,
                    step=0.01
                )

            ocean_options = sorted(
                data["ocean_proximity"]
                .dropna()
                .astype(str)
                .unique()
            )

            ocean = st.selectbox(
                "Ocean proximity",
                ocean_options
            )

            st.divider()

            st.markdown("**Housing details**")

            c1, c2 = st.columns(2)

            with c1:
                age = st.number_input(
                    "Median housing age (years)",
                    min_value=0.0,
                    value=30.0,
                    step=1.0
                )

                rooms = st.number_input(
                    "Total rooms",
                    min_value=1.0,
                    value=2000.0,
                    step=100.0
                )

                bedrooms = st.number_input(
                    "Total bedrooms",
                    min_value=0.0,
                    value=400.0,
                    step=10.0
                )

            with c2:
                population = st.number_input(
                    "Population",
                    min_value=1.0,
                    value=1000.0,
                    step=50.0
                )

                households = st.number_input(
                    "Households",
                    min_value=1.0,
                    value=350.0,
                    step=10.0
                )

                income = st.number_input(
                    "Median income (in tens of thousands)",
                    min_value=0.0,
                    value=5.0,
                    step=0.1
                )

            submitted = st.form_submit_button(
                "Estimate house price",
                type="primary",
                use_container_width=True
            )

    with right:

        if submitted:

            new_house = pd.DataFrame([{
                "longitude": longitude,
                "latitude": latitude,
                "housing_median_age": age,
                "total_rooms": rooms,
                "total_bedrooms": bedrooms,
                "population": population,
                "households": households,
                "median_income": income,
                "ocean_proximity": ocean
            }])

            model, _ = models[best_model_name]

            if best_model_name == "Simple Linear Regression":
                predicted_price = model.predict(
                    new_house[["median_income"]]
                )[0]
            else:
                predicted_price = model.predict(new_house)[0]

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Estimated median house value</div>
                <div class="result-price">${predicted_price:,.0f}</div>
                <div class="result-label">
                    Approximately ${predicted_price / 100000:,.2f} lakh
                </div>
                <div class="result-divider"></div>
                <div class="result-row">
                    <span>Selected model</span>
                    <b>{best_model_name}</b>
                </div>
                <div class="result-row">
                    <span>Median income</span>
                    <b>${income:.2f} × 10,000</b>
                </div>
                <div class="result-note">
                    This prediction is an estimate based on the California
                    Housing dataset. It is not a professional property valuation.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-card">
                <div class="result-label">Your estimated market price</div>
                <div class="result-price">---</div>
                <div class="result-label">
                    Your prediction will appear here.
                </div>
                <div class="result-divider"></div>
                <div class="result-row">
                    <span>Regression models</span>
                    <b>3</b>
                </div>
                <div class="result-row">
                    <span>Dataset</span>
                    <b>California Housing</b>
                </div>
                <div class="result-note">
                    Enter the property details and click Estimate house price
                    to generate a prediction.
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.info(
            f"Best performing model: {best_model_name}"
        )


# --------------------------------------------------
# TAB 2: MODEL COMPARISON
# --------------------------------------------------

with tab2:

    st.markdown(
        '<div class="section-heading">Regression model performance</div>',
        unsafe_allow_html=True
    )

    st.success(
        f"Best model based on lowest test MSE: {best_model_name}"
    )

    st.dataframe(
        metrics.style.format({
            "MSE": "{:,.2f}",
            "RMSE": "${:,.2f}",
            "MAE": "${:,.2f}",
            "R2 Score": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=metrics,
        x="Model",
        y="R2 Score",
        ax=ax
    )

    ax.set_title(
        "R² Score Comparison",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel("Regression Model")
    ax.set_ylabel("R² Score")
    ax.tick_params(axis="x", rotation=10)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Models are evaluated on the same test set. "
        "The best model is selected using the lowest Mean Squared Error."
    )


# --------------------------------------------------
# TAB 3: DATASET
# --------------------------------------------------

with tab3:

    st.markdown(
        '<div class="section-heading">California Housing Dataset</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    a.metric("Dataset records", f"{len(data):,}")
    b.metric("Input features", "9")
    c.metric("Prediction target", "Median house value")

    st.markdown("### About the dataset")

    st.write("""
    This project uses the California Housing dataset to predict
    median house values based on housing and geographical attributes.

    The dataset includes location, housing age, total rooms,
    bedrooms, population, households, median income and ocean proximity.
    """)

    st.markdown("### Dataset preview")

    st.dataframe(
        data.head(10),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    SmartHouse | House Price Prediction using Regression
    <br>
    Built with Python, Streamlit and Scikit-learn
</div>
""", unsafe_allow_html=True)
