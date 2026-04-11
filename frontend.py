import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from backend import run_oie

st.title("OIE - Outlier Explanation System")

file = st.file_uploader("Upload a CSV dataset", type="csv")

if file:
    df = pd.read_csv(file)
    cols_to_use = st.multiselect("Select columns to include in analysis", options=list(df.columns), default=list(df.columns))
    df = df[cols_to_use]
    st.subheader("Data Preview")
    st.dataframe(df)

    st.subheader("Settings")
    n_clusters = st.slider("Number of Clusters", 2, 10, 3)
    max_depth = st.slider("Max Rule Depth", 1, 10, 4)
    contamination = st.slider("Estimated Outlier %", 0.01, 0.5, 0.1)

    if st.button("Run OIE"):
        results = run_oie(df, n_clusters=n_clusters, max_depth=max_depth, contamination=contamination)

        # scatter plot section
        st.subheader("Cluster Scatter Plot")
        cols = list(df.columns)
        x_col = st.selectbox("X Axis", cols, index=0)
        y_col = st.selectbox("Y Axis", cols, index=1)

        meta = results['_meta']
        plot_df = meta['df'].copy()
        plot_df['cluster'] = meta['cluster_assignments']
        plot_df['is_outlier'] = meta['outlier_labels'] == -1

        fig, ax = plt.subplots()
        for cid in range(n_clusters):
            cluster_points = plot_df[(plot_df['cluster'] == cid) & (~plot_df['is_outlier'])]
            ax.scatter(cluster_points[x_col], cluster_points[y_col], label=f"Cluster {cid}", alpha=0.6)

        # plot outliers on top in red
        outlier_points = plot_df[plot_df['is_outlier']]
        ax.scatter(outlier_points[x_col], outlier_points[y_col], color='red', marker='x', label='Outlier', zorder=5)

        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.legend()
        st.pyplot(fig)

        # rules section
        for cluster_id, data in results.items():
            if cluster_id == '_meta':
                continue
            st.subheader(f"Cluster {cluster_id}")
            st.write(f"Outliers: {data['num_outliers']} | Inliers: {data['num_inliers']}")
            for rule in data['rules']:
                st.markdown(f"- {rule}")