# sklearn is a python machine learning library with lots of prebuilt algorithms that I can
# use to reproduce OIE. I use their LOF algorithm for outlier detection (step 1), K-means
# algorithm for clustering (step 2), and DecisionTree for rule generation (step 3)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree

def parse_outlier_rules(rules_text):
    lines = rules_text.split('\n')
    path = []
    outlier_rules = []

    for line in lines:
        if not line.strip():
            continue
        depth = line.count('|   ')
        condition = line.strip().lstrip('|--- ').strip()

        path = path[:depth]

        if 'class: -1' in condition:
            outlier_rules.append(' AND '.join(path) + ' → OUTLIER')
        else:
            path.append(condition)

    return outlier_rules

def run_oie(df, n_clusters=3, max_depth=4, contamination=0.1):

    # step 1: lof outlier detection
    # scores each point by comparing it to its neighbor, labels outliers as -1, inliers as 1
    lof = LocalOutlierFactor(contamination=contamination)
    #returns array of 1s and -1s for each row
    labels = lof.fit_predict(df)

    # step 2: k-means clustering
    # split data into n_clusters different groups based on similarity
    # random_state=42 is there to make it reproducible on every run of the same data
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    # returns array of numbers to show which cluster each row belongss to
    cluster_assignments = kmeans.fit_predict(df)

    # step 3: for each cluster, train a decision tree and extract rules
    results = {}
    for cluster_id in range(n_clusters):

        # boolean for which rows belong to this cluster
        cluster_boolean = cluster_assignments == cluster_id

        # filter dataframe and labels down to just this iterations clusters rows
        cluster_data = df[cluster_boolean]
        #the outlier/inlier labels for just this cluster
        cluster_labels = labels[cluster_boolean]

        # train a decision tree to learn what seperates outliers from inliers in this cluster
        # max_depth limits how mant conditions a rule can have (user given param)
        dt = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        dt.fit(cluster_data, cluster_labels)

        #export the tree as human readable text then get just the outlier paths
        rules_text = tree.export_text(dt, feature_names=list(df.columns))

        results[cluster_id] = {
            "rules": parse_outlier_rules(rules_text),
            "num_outliers": (cluster_labels == -1).sum(),
            "num_inliers": (cluster_labels == 1).sum()
        }

    # attach full labels and cluster assignments for scatter plot on frontend
    results['_meta'] = {
        "cluster_assignments": cluster_assignments,
        "outlier_labels": labels,
        "df": df
    }

    return results