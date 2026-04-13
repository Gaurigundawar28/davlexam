import json
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Air Quality Pattern Analysis", layout="wide")

st.title("Air Quality Pattern Analysis")
st.markdown(
    "Use the frontend to call the Python backend, cluster cities by pollution patterns, and explore insights from the air quality dataset."
)

backend_url = st.text_input("Backend URL", "http://localhost:5000")
cluster_count = st.slider("Number of clusters", 2, 8, 3)
refresh = st.button("Run clustering")

if refresh:
    try:
        endpoint = f"{backend_url.rstrip('/')}/api/cluster?k={cluster_count}"
        response = requests.get(endpoint, timeout=10)
        response.raise_for_status()
        payload = response.json()

        st.success(f"Loaded clustering result for k={payload['k']}")

        city_df = pd.DataFrame(payload["cities"])
        summary_df = pd.DataFrame(payload["cluster_summary"])

        st.header("Cluster Summary")
        st.write(
            "Each cluster groups cities with similar average pollution patterns across PM2.5, PM10, NO2, SO2, O3, CO and AQI."
        )
        st.dataframe(summary_df)

        st.header("Cluster Counts")
        counts = city_df["cluster"].value_counts().sort_index()
        st.bar_chart(counts)

        st.header("City cluster assignments")
        selected_cluster = st.selectbox(
            "Filter by cluster", options=[None] + sorted(city_df["cluster"].unique().tolist())
        )
        if selected_cluster is not None:
            filtered = city_df[city_df["cluster"] == selected_cluster]
            st.write(filtered)
        else:
            st.write(city_df)

        if not summary_df.empty and "cities" in summary_df.columns:
            st.header("Cluster Insights")
            for _, row in summary_df.iterrows():
                with st.expander(f"Cluster {int(row['cluster'])} — {int(row['city_count'])} cities"):
                    st.write(
                        {
                            "Average PM2.5": row.get("PM2.5"),
                            "Average PM10": row.get("PM10"),
                            "Average NO2": row.get("NO2"),
                            "Average SO2": row.get("SO2"),
                            "Average O3": row.get("O3"),
                            "Average CO": row.get("CO"),
                            "Average AQI": row.get("AQI"),
                        }
                    )
                    st.write("Cities in this cluster:")
                    st.write(row.get("cities", []))

    except requests.RequestException as err:
        st.error(f"Backend request failed: {err}")
    except json.JSONDecodeError:
        st.error("Received invalid JSON from backend.")
    except Exception as ex:
        st.error(f"Unexpected error: {ex}")

st.sidebar.header("How to use")
st.sidebar.markdown(
    "1. Start the backend: `python backend.py`\n"
    "2. Open this frontend: `streamlit run frontend.py`\n"
    "3. Pick a cluster count and click Run clustering."
)
