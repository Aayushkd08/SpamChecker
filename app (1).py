import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="AI Symptom Checker", page_icon="🩺", layout="wide")

st.title("🩺 AI-Based Disease Classification (Symptom Checker)")
st.markdown("Select your symptoms below and our **Decision Tree** model will predict the most likely disease along with its **description** and **precautions**.")

# Download & load dataset from Kaggle
@st.cache_data
def load_and_prepare_data():
    path = kagglehub.dataset_download("itachi9604/disease-symptom-description-dataset")
    df = pd.read_csv(os.path.join(path, "dataset.csv"))
    desc_df = pd.read_csv(os.path.join(path, "symptom_Description.csv"))
    prec_df = pd.read_csv(os.path.join(path, "symptom_precaution.csv"))

    # Clean whitespace & underscores in symptom names
    symptom_cols = [c for c in df.columns if c.startswith("Symptom")]
    for col in symptom_cols:
        df[col] = df[col].fillna("").astype(str).str.strip().str.replace(" ", "_")

    # Collect all unique valid symptoms
    all_symptoms = sorted({
        s for col in symptom_cols for s in df[col].unique()
        if s not in ("nan", "None", "")
    })

    # One-hot encode symptoms into binary matrix (1 = present, 0 = absent)
    X = pd.DataFrame(0, index=df.index, columns=all_symptoms)
    for col in symptom_cols:
        for i, val in enumerate(df[col]):
            if val in X.columns:
                X.iat[i, X.columns.get_loc(val)] = 1

    y = df["Disease"].str.strip()
    return X, y, all_symptoms, desc_df, prec_df

with st.spinner("Loading symptom dataset & training Decision Tree..."):
    X, y, all_symptoms, desc_df, prec_df = load_and_prepare_data()

# Sidebar model settings
st.sidebar.header("⚙️ Model Controls")
max_depth = st.sidebar.slider("Tree Max Depth", min_value=5, max_value=40, value=25)
criterion = st.sidebar.selectbox("Split Criterion", ["gini", "entropy"])

# Train/test split & Decision Tree training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf = DecisionTreeClassifier(max_depth=max_depth, criterion=criterion, random_state=42)
clf.fit(X_train, y_train)
test_acc = accuracy_score(y_test, clf.predict(X_test))

# Top summary metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Samples", f"{len(X):,}")
m2.metric("Diseases Covered", y.nunique())
m3.metric("Total Symptoms", len(all_symptoms))
m4.metric("Test Accuracy", f"{test_acc*100:.1f}%")

st.divider()

# Interactive Symptom Selector
st.subheader("🧪 Select Your Symptoms")
display_names = {s: s.replace("_", " ").title() for s in all_symptoms}
selected_display = st.multiselect(
    "Choose 2 or more symptoms for best results:",
    options=list(display_names.values()),
    default=["Itching", "Skin Rash"]
)

reverse_map = {v: k for k, v in display_names.items()}
selected_raw = [reverse_map[name] for name in selected_display]

if st.button("🔍 Predict Disease", type="primary") and selected_raw:
    input_vec = pd.DataFrame(0, index=[0], columns=all_symptoms)
    for s in selected_raw:
        if s in input_vec.columns:
            input_vec.at[0, s] = 1

    proba = clf.predict_proba(input_vec)[0]
    classes = clf.classes_
    top_idx = np.argsort(proba)[::-1][:3]
    best_disease = classes[top_idx[0]]
    best_conf = proba[top_idx[0]] * 100

    st.success(f"### 🏥 Predicted Disease: **{best_disease}** (Confidence: {best_conf:.1f}%)")

    # Show Description
    desc_row = desc_df[desc_df["Disease"].str.strip().str.lower() == best_disease.lower()]
    if not desc_row.empty:
        st.info(f"**About {best_disease}:** {desc_row.iloc[0]['Description']}")

    # Show Precautions
    prec_row = prec_df[prec_df["Disease"].str.strip().str.lower() == best_disease.lower()]
    if not prec_row.empty:
        st.markdown("**Recommended Precautions:**")
        for col in ["Precaution_1", "Precaution_2", "Precaution_3", "Precaution_4"]:
            val = prec_row.iloc[0].get(col)
            if pd.notna(val) and str(val).strip():
                st.write(f"- {str(val).strip().capitalize()}")

    # Show Top 3 Matches
    with st.expander("📊 See Top 3 Possible Matches"):
        for idx in top_idx:
            st.write(f"**{classes[idx]}:** {proba[idx]*100:.1f}%")

elif not selected_raw:
    st.warning("Please select at least one symptom above.")

st.divider()

# Visuals for Viva / Presentation
tab1, tab2 = st.tabs(["🌳 Decision Tree Preview (Top 3 Levels)", "⭐ Top Important Symptoms"])

with tab1:
    st.caption("Showing only the top 3 levels of the tree so it stays readable (full tree has many branches for 41 diseases).")
    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(
        clf,
        max_depth=3,
        feature_names=[s.replace("_", " ") for s in all_symptoms],
        class_names=clf.classes_,
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax
    )
    st.pyplot(fig)

with tab2:
    importances = pd.Series(clf.feature_importances_, index=[s.replace("_", " ").title() for s in all_symptoms])
    top15 = importances.sort_values(ascending=False).head(15).sort_values()
    fig_imp, ax_imp = plt.subplots(figsize=(8, 5))
    top15.plot(kind="barh", color="teal", ax=ax_imp)
    ax_imp.set_title("Top 15 Most Influential Symptoms")
    ax_imp.set_xlabel("Importance Score")
    st.pyplot(fig_imp)

st.caption("Educational AI micro-project using Kaggle's Disease Symptom Prediction dataset. Not a substitute for professional medical advice.")
