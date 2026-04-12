#streamlit frontend import
import streamlit as st
# pandas for easy data management w the csv
import pandas as pd
#matplotlib for scatterplot
import matplotlib.pyplot as plt
#import backend function
from backend import run_oie

#give it a title
st.title("OIE - Outlier Explanation System")

#file upload widget on screen for users to enter csv files for outlier detection
file = st.file_uploader("Upload a CSV dataset", type="csv")

# when a file is uploaded render the rest of the controls. not needed until a file is selected
if file:

    # use pandas to read the csv -> a dataframe
    df = pd.read_csv(file)
    
    # render an element that shows all cols and lets them delete any they dont want analyze, then dataframe var is updated
    cols_to_use = st.multiselect("Select columns to include in analysis", options=list(df.columns), default=list(df.columns))
    df = df[cols_to_use]

    # preview of the csv file just for visual confirmation to the user the file uploaded looks right + some sample data
    st.subheader("Data Preview")
    st.dataframe(df)

    # settings sliders for the 3 main params needed before we analyze
    st.subheader("Settings")
    #need at least 2 clusters, max 10 just for this reproduction
    n_clusters = st.slider("Number of Clusters", 2, 10, 3)
    # needs at least 1 rule explaining it, max of 10 for this reproduction
    max_depth = st.slider("Max Rule Depth", 1, 10, 4)

    contamination = st.slider("Estimated Outlier Percentage", 0.01, 0.5, 0.1)

    # if we click the button to run it after specifying our params
    if st.button("Run OIE"):

        #store the reuslts in session_state so they persist on new axis chosen in results scatterp plot
        st.session_state.results = run_oie(df, n_clusters=n_clusters, max_depth=max_depth, contamination=contamination)
        st.session_state.n_clusters = n_clusters

    # only sow results section if results exist in the session_state
    if 'results' in st.session_state:
        results = st.session_state.results
        n_clusters = st.session_state.n_clusters

        # scatter plot section
        st.subheader("Cluster Scatter Plot")

        # let user pick which 2 cols to use as x and y axes of scatter plot
        # defaults to cols 0 and 1 in the uploaded csv
        cols = list(df.columns)
        x_col = st.selectbox("X Axis", cols, index=0)
        y_col = st.selectbox("Y Axis", cols, index=1)

        # get the plot data out of the _meta key in results var
        meta = results['_meta']
        plot_df = meta['df'].copy()

        # whcich cluster ech row belongs to (0,1,2,3,etc)
        plot_df['cluster'] = meta['cluster_assignments']

        # LOF returns -1 for outliers, 1 for inliers
        plot_df['is_outlier'] = meta['outlier_labels'] == -1

        fig, ax = plt.subplots()

        # plot inliers for each cluster in a different color
        # skip outliers here so they can be plotted seperately in red
        for cid in range(n_clusters):
            cluster_points = plot_df[(plot_df['cluster'] == cid) & (~plot_df['is_outlier'])]
            ax.scatter(cluster_points[x_col], cluster_points[y_col], label=f"Cluster {cid}", alpha=0.6)

        # plot outliers on top in red X marks to stand out from others
        # zorder=5 ensures they render on top of the cluster dots
        outlier_points = plot_df[plot_df['is_outlier']]
        ax.scatter(outlier_points[x_col], outlier_points[y_col], color='red', marker='x', label='Outlier', zorder=5)

        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.legend()
        # render the matplotlib figure in the streamlit frontend
        st.pyplot(fig)

        # rules section
        # iterate thru ach cluster in the results dict var
        for cluster_id, data in results.items():

            # if metadata entry skip it
            if cluster_id == '_meta':
                continue

            st.subheader(f"Cluster {cluster_id}")
            st.write(f"Outliers: {data['num_outliers']} | Inliers: {data['num_inliers']}")

            # each rule is a string similar to an SQL conditional statement
            # render each on the frontend as a markdown bullet point
            for rule in data['rules']:
                st.markdown(f"- {rule}")