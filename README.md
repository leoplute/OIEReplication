# OIE - Outlier Explanation System

A reproduction of the OIE system from SIGMOD 2025. Takes a CSV dataset, detects outliers using Local Outlier Factor, clusters the data with K-means, and generates human-readable rules explaining *why* data points are outliers using decision trees.

## How to Run

1. Install dependencies:
```
pip3 install streamlit pandas scikit-learn
```

2. Run the app:
```
streamlit run frontend.py
```

3. Upload a CSV, adjust the settings sliders, and hit **Run OIE**.