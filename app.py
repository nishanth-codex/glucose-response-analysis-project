import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

DB_PATH = "warehouse.db"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
def load_data():
    try:
        query = '''
        SELECT
            m."Meal Type" AS meal_type,
            m.Calories, m.Carbs, m.Protein,
            m.Fat, m.Fiber,
            m.participant_id,
            CAST(m.meal_id AS INTEGER) AS meal_id,
            a."Libre GL" AS glucose,
            a.METs,
            a.HR,
            ROW_NUMBER() OVER (
                PARTITION BY a.participant_id, a.meal_interval_id
                ORDER BY a.time_id
            ) AS minute_after_meal,
            p.Age,
            p.BMI
        FROM fact_meal m
        JOIN fact_activity a
            ON m.meal_id = a.meal_interval_id
            AND m.participant_id = a.participant_id
        JOIN dim_participant p
            ON m.participant_id = p.participant_id
        '''
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql(query, conn)
        conn.close()

        for col in df.columns:
            if 'str' in str(df[col].dtype).lower():
                df[col] = df[col].astype(str)
        return df
    except Exception as e:
        print(f"⚠️ Database load failed: {e}")
        return pd.DataFrame()

df = load_data()
if df.empty:
    raise RuntimeError("Failed to load data. Check warehouse.db and SQL query.")

# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------
def classify_activity(avg_mets):
    if avg_mets < 1.5:
        return "Sedentary"
    elif avg_mets < 3:
        return "Light"
    elif avg_mets < 6:
        return "Moderate"
    return "Vigorous"

act_sum = (
    df[df['minute_after_meal'] <= 30]
    .groupby(['participant_id', 'meal_id'])
    .agg(avg_mets=('METs', 'mean'))
    .reset_index()
)
act_sum['activity_level'] = act_sum['avg_mets'].apply(classify_activity)

peak = (
    df.groupby(['participant_id', 'meal_id'])['glucose']
    .max()
    .reset_index(name='peak_glucose')
)

baseline = (
    df[df['minute_after_meal'] == 1]
    .groupby(['participant_id', 'meal_id'])['glucose']
    .mean()
    .reset_index(name='baseline_glucose')
)

meal_meta = (
    df.groupby(['participant_id', 'meal_id'])
    .agg(
        meal_type=('meal_type', 'first'),
        Calories=('Calories', 'first'),
        Carbs=('Carbs', 'first'),
        Protein=('Protein', 'first'),
        Fat=('Fat', 'first'),
        Fiber=('Fiber', 'first'),
        Age=('Age', 'first'),
        BMI=('BMI', 'first')
    )
    .reset_index()
)

meal_df = (
    meal_meta
    .merge(peak, on=['participant_id', 'meal_id'])
    .merge(baseline, on=['participant_id', 'meal_id'])
    .merge(act_sum, on=['participant_id', 'meal_id'])
)
meal_df['glucose_rise'] = meal_df['peak_glucose'] - meal_df['baseline_glucose']

# --------------------------------------------------
# KMEANS CLUSTERING
# --------------------------------------------------
cluster_features = [
    'glucose_rise', 'peak_glucose', 'Carbs',
    'Protein', 'Fat', 'Fiber', 'avg_mets',
    'BMI', 'Age'
]
cluster_data = meal_df[cluster_features].dropna().copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(cluster_data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_data['cluster'] = kmeans.fit_predict(X_scaled)

cluster_map = {}
cluster_means = cluster_data.groupby('cluster')['glucose_rise'].mean().sort_values()
for i, c in enumerate(cluster_means.index):
    if i == 0:
        cluster_map[c] = "Low Responders"
    elif i == 1:
        cluster_map[c] = "Moderate Responders"
    else:
        cluster_map[c] = "High Responders"

cluster_data['cluster_label'] = cluster_data['cluster'].map(cluster_map)
meal_df.loc[cluster_data.index, 'cluster_label'] = cluster_data['cluster_label']

# PCA for visualization
pca = PCA(n_components=2)
pca_result = pca.fit_transform(X_scaled)
cluster_data['PCA1'] = pca_result[:, 0]
cluster_data['PCA2'] = pca_result[:, 1]

# --------------------------------------------------
# VISUALIZATION FUNCTIONS
# --------------------------------------------------
def plot_glucose_curve(meal_type, activity_level):
    subset = df.copy()
    if meal_type != "All":
        subset = subset[subset['meal_type'] == meal_type]

    merged = subset.merge(
        act_sum[['participant_id', 'meal_id', 'activity_level']],
        on=['participant_id', 'meal_id'],
        how='left'
    )

    if activity_level != "All":
        merged = merged[merged['activity_level'] == activity_level]

    curve = (
        merged.groupby('minute_after_meal')['glucose']
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(curve['minute_after_meal'], curve['glucose'], linewidth=3, marker='o')
    ax.set_title(f"Glucose Curve: {meal_type} | {activity_level}")
    ax.set_xlabel("Minutes After Meal")
    ax.set_ylabel("Blood Glucose (mg/dL)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig

def plot_clusters():
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=cluster_data,
        x='PCA1', y='PCA2',
        hue='cluster_label',
        palette='Set2',
        alpha=0.7,
        s=100,
        ax=ax
    )
    ax.set_title("K-Means Clustering of Glucose Response")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig

def participant_summary(pid):
    sub = meal_df[meal_df['participant_id'] == pid]
    if sub.empty:
        return "No participant data found."
    
    summary = f"""
Participant ID: {pid}
Total Meals Logged: {len(sub)}
Average Glucose Rise: {sub['glucose_rise'].mean():.2f} mg/dL
Average Peak Glucose: {sub['peak_glucose'].mean():.2f} mg/dL
Average METs: {sub['avg_mets'].mean():.2f}
Most Common Cluster: {sub['cluster_label'].mode()[0] if not sub['cluster_label'].mode().empty else 'N/A'}
    """
    return summary

# --------------------------------------------------
# GRADIO UI
# --------------------------------------------------
meal_choices = ["All"] + sorted(df['meal_type'].dropna().unique().tolist())
activity_choices = ["All", "Sedentary", "Light", "Moderate", "Vigorous"]
participant_choices = sorted(meal_df['participant_id'].dropna().unique().tolist())

with gr.Blocks(title="Glucose Response Analytics Dashboard") as demo:
    gr.Markdown("""
# Glucose Response Analytics Dashboard
### Physiological Meal Response Analysis using CGMacros Warehouse
Explore how meal composition and physical activity influence post-meal glucose patterns.
    """)

    with gr.Tab("Glucose Analysis"):
        with gr.Row():
            meal_input = gr.Dropdown(meal_choices, value="All", label="Meal Type")
            activity_input = gr.Dropdown(activity_choices, value="All", label="Activity Level")
        plot_output = gr.Plot()
        analyze_btn = gr.Button("Generate Glucose Curve")
        analyze_btn.click(fn=plot_glucose_curve, inputs=[meal_input, activity_input], outputs=plot_output)

    with gr.Tab("Clustering Explorer"):
        cluster_plot = gr.Plot(value=plot_clusters())

    with gr.Tab("Participant Summary"):
        participant_input = gr.Dropdown(participant_choices, label="Participant ID")
        participant_output = gr.Textbox(lines=8)
        participant_btn = gr.Button("Analyze Participant")
        participant_btn.click(fn=participant_summary, inputs=participant_input, outputs=participant_output)

    gr.Markdown("""
---
### Project Components:
- Data Warehouse (SQLite)
- Meal-based physiological analytics
- Statistical pattern analysis
- K-Means clustering
- Interactive Gradio dashboard
    """)

# --------------------------------------------------
# RUN
# --------------------------------------------------
if __name__ == "__main__":
    print("Launching dashboard...")
    demo.launch(share=True, inbrowser=True)