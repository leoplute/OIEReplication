import streamlit as st
import pandas as pd
from backend import run_oie

# main title
st.title("OIE - Outlier Explanation System")

# csv file upload spot
file = st.file_uploader("Upload a CSV dataset", type="csv")

# only show rest once a file is uploaded
if file:
    df = pd.read_csv(file)
    st.subheader("Data Preview")
    st.dataframe(df)

    # settings section
    # - here is where the user will select # of clusters, max rule depth, and the 
    #    estimate outlier %, all in sliders
    st.subheader("Settings")
    # slider first val = name
    # slider second val = least, third val = most, fourth val = default val
    n_clusters = st.slider("Number of Clusters", 2, 10, 3)
    max_depth = st.slider("Max Rule Depth", 1, 10, 4)
    contamination = st.slider("Estimated Outlier %", 0.01, 0.5, 0.1)

    # btn to run OIE
    if st.button("Run OIE"):

        # once ran, call the backend function to do the actual analysis
        results = run_oie(df, n_clusters=n_clusters, max_depth=max_depth, contamination=contamination)

        # display results in a simple way for now
        for cluster_id, data in results.items():
            st.subheader(f"Cluster {cluster_id}")
            st.write(f"Outliers: {data['num_outliers']} | Inliers: {data['num_inliers']}")
            for rule in data['rules']:
                st.markdown(f"- {rule}")