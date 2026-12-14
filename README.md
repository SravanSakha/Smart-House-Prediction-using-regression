# 🏡 Smart House Price Prediction

An interactive Machine Learning application that predicts median house values using regression techniques and the California Housing Dataset.

<p align="center">
  <a href="https://smart-house-prediction-using-regression-9ax4wejpktvudwpmzqhsfr.streamlit.app/">
    <strong>🚀 Live Demo</strong>
  </a>
</p>

## 📌 Project Overview

Smart House Price Prediction is a machine learning project that analyzes housing attributes to estimate median house values.

The application implements and compares three regression algorithms, allowing users to generate predictions through an interactive Streamlit interface.

## ✨ Features

- **House Price Prediction:** Estimate median house values using housing-related inputs.
- **Multiple Regression Models:** Compare three different regression approaches.
- **Model Evaluation:** Evaluate performance using MSE, RMSE, MAE and R² Score.
- **Interactive Interface:** User-friendly web application built with Streamlit.
- **Dataset Exploration:** View dataset information and sample records.

## 🤖 Machine Learning Models

The project implements the following algorithms:

1. **Simple Linear Regression** – Uses median income as the predictor.
2. **Multiple Linear Regression** – Uses multiple numerical and categorical housing features.
3. **Polynomial Regression** – Uses degree-2 polynomial transformation for median income along with other housing features.

The best-performing model is automatically selected based on the lowest Mean Squared Error (MSE) on the test dataset.

## 📊 Dataset

**California Housing Dataset**

The dataset contains housing information such as:

- Longitude and Latitude
- Housing Median Age
- Total Rooms and Bedrooms
- Population
- Households
- Median Income
- Ocean Proximity

**Target Variable:** Median House Value

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Streamlit | Web Application |
| Pandas | Data Processing |
| NumPy | Numerical Computation |
| Scikit-learn | Machine Learning |
| Matplotlib | Data Visualization |
| Seaborn | Model Visualization |

## 📂 Project Structure

```text
Smart-House-Prediction-using-regression/
│
├── app.py
├── housing.csv
├── house_data.csv
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/SravanSakha/Smart-House-Prediction-using-regression.git
```

**2. Navigate to the project directory**

```bash
cd Smart-House-Prediction-using-regression
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

The application will open in your browser.

## 📈 Model Evaluation

The models are evaluated using:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R² Score

The application provides a comparison of these metrics to identify the best-performing regression model.

## 🌐 Live Application

Try the application here:

**[Smart House Price Prediction – Live Demo](https://smart-house-prediction-using-regression-9ax4wejpktvudwpmzqhsfr.streamlit.app/)**

## 👨‍💻 Author

**Sravan Sakha**

- GitHub: [SravanSakha](https://github.com/SravanSakha)
- LinkedIn: [Sravan Sakha](https://linkedin.com/in/sravan-sakha)

---

*Developed as a Machine Learning project using Python and Regression Techniques.*
