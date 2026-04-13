import pandas as pd
from flask import Flask, jsonify, request
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

CSV_PATH = "city_day.csv"
NUMERIC_FEATURES = ["PM2.5", "PM10", "NO2", "SO2", "O3", "CO", "AQI"]


def load_city_data(csv_path=CSV_PATH):
    df = pd.read_csv(csv_path)
    if "Date" in df.columns:
        df = df.drop(columns=["Date"])

    df = df.set_index("City")
    df = df[NUMERIC_FEATURES]
    return df


def preprocess_city_data(df):
    imputer = SimpleImputer(strategy="median")
    scaled = StandardScaler()
    values = imputer.fit_transform(df)
    values = scaled.fit_transform(values)
    return values, imputer, scaled


def cluster_city_data(df, n_clusters=3):
    values, _, _ = preprocess_city_data(df)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(values)
    return labels, model


def build_summary(df, labels):
    summary = df.copy()
    summary["cluster"] = labels
    cluster_summary = summary.groupby("cluster").mean().round(2)
    cluster_summary["city_count"] = summary.groupby("cluster").size()
    cluster_summary = cluster_summary.reset_index()
    cluster_summary["cities"] = cluster_summary["cluster"].apply(
        lambda c: sorted(summary[summary["cluster"] == c].index.tolist())
    )
    return cluster_summary.to_dict(orient="records")


def create_app():
    app = Flask(__name__)
    city_df = load_city_data()

    @app.route("/api/health")
    def health():
        return jsonify({"status": "ok", "cities": int(city_df.index.nunique()), "features": NUMERIC_FEATURES})

    @app.route("/api/cluster")
    def cluster():
        k = request.args.get("k", default=3, type=int)
        if k < 2 or k > 10:
            return jsonify({"error": "k must be between 2 and 10"}), 400

        labels, _ = cluster_city_data(city_df, n_clusters=k)
        summary = build_summary(city_df, labels)
        city_cluster = [
            {"city": city, "cluster": int(label)}
            for city, label in zip(city_df.index.tolist(), labels)
        ]

        return jsonify(
            {
                "k": k,
                "row_count": int(len(city_df)),
                "cities": city_cluster,
                "cluster_summary": summary,
                "feature_names": NUMERIC_FEATURES,
            }
        )

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=5000, debug=True)
