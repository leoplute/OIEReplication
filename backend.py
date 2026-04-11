import pandas as pd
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

    # Step 1: LOF outlier detection
    lof = LocalOutlierFactor(contamination=contamination)
    labels = lof.fit_predict(df)

    # Step 2: K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_assignments = kmeans.fit_predict(df)

    # Step 3: For each cluster, train a decision tree and extract rules
    results = {}

    for cluster_id in range(n_clusters):
        cluster_mask = cluster_assignments == cluster_id
        cluster_data = df[cluster_mask]
        cluster_labels = labels[cluster_mask]

        dt = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        dt.fit(cluster_data, cluster_labels)

        rules_text = tree.export_text(dt, feature_names=list(df.columns))

        results[cluster_id] = {
            "rules": parse_outlier_rules(rules_text),
            "num_outliers": (cluster_labels == -1).sum(),
            "num_inliers": (cluster_labels == 1).sum()
        }

    # attach full labels and cluster assignments for scatter plot
    results['_meta'] = {
        "cluster_assignments": cluster_assignments,
        "outlier_labels": labels,
        "df": df
    }

    return results