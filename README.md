# Demand Forecasting & Causal Impact Dashboard 

An interactive dashboard that combines demand forecasting with causal impact analysis to support data-driven decision making.

Built using Streamlit, this system allows users to predict demand and evaluate the effect of external factors like promotions.

## Key Features

*  Demand prediction using a trained machine learning model
*  Manual causal impact analysis (pre vs post intervention)
*  Interactive dashboard for category & product selection
*  Real-time visualization of actual vs counterfactual demand
*  Cumulative impact tracking

##  What makes this different

Most forecasting systems only predict demand.
This project also estimates **what would have happened without an event**, helping measure real impact.

##  Tech Stack

* Python
* Streamlit
* Pandas, NumPy
* Scikit-learn (Linear Regression)
* Matplotlib

## How to Run

1. Clone the repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Run the app

```bash
streamlit run app.py
```

## How it works

 Users select category/product
 System aggregates daily demand
 ML model predicts future demand based on inputs
 Causal analysis compares:

   Actual demand
   Counterfactual (predicted without intervention)

##  Project Structure

`app.py` → Main dashboard
`data/` → Dataset (retail_sales.csv)
`outputs/models/` → Trained model & features

##  Limitations

1. Uses linear regression for causal estimation (simplified approach)
2. Accuracy depends on data quality
3. Not a full Bayesian causal model

## Future Improvements

1. Use advanced causal models (Bayesian / DoWhy)
2. Add real-time data pipeline
3. Improve model accuracy with more features

This project is developed for academic and learning purposes.
