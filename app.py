import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# --- Page Configuration ---
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Styling ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-title {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #FF4B4B, #FF8E53);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    
    .card {
        background-color: #f9f9fb;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #eef0f5;
        box-shadow: 0 4px 6px rgba(0,0,0,0.02);
        margin-bottom: 1.5rem;
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #e0f7fa 0%, #80deea 100%);
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        border: none;
        box-shadow: 0 8px 16px rgba(0,0,0,0.05);
        color: #006064;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #FF4B4B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Ensure Models Directory Exists ---
os.makedirs("models", exist_ok=True)
MODEL_PATH = "models/iris_model.joblib"

# --- Load Dataset Helper ---
@st.cache_data
def get_iris_dataset():
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=[
        "sepal_length", "sepal_width", "petal_length", "petal_width"
    ])
    df["species_id"] = iris.target
    # Mapping to target names
    species_map = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
    df["species"] = df["species_id"].map(species_map)
    return df, iris.target_names, iris.feature_names

df, target_names, raw_feature_names = get_iris_dataset()

# --- Initialize Session State ---
if 'trained_model' not in st.session_state:
    st.session_state['trained_model'] = None
    st.session_state['model_name'] = None

# Load model from disk if it exists and session_state is empty
if st.session_state['trained_model'] is None and os.path.exists(MODEL_PATH):
    try:
        loaded = joblib.load(MODEL_PATH)
        st.session_state['trained_model'] = loaded.get('model')
        st.session_state['model_name'] = loaded.get('name', 'Saved Model')
    except Exception as e:
        pass

# --- Sidebar Navigation ---
st.sidebar.image("https://images.unsplash.com/photo-1527380961158-a29a15758140?auto=format&fit=crop&q=80&w=200", use_column_width=True)
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🌸 Interactive Predictor", "📊 Dataset Explorer & EDA", "⚙️ Model Training & Evaluation"]
)

# --- PAGE 1: INTERACTIVE PREDICTOR ---
if page == "🌸 Interactive Predictor":
    st.markdown('<h1 class="main-title">Iris Species Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Enter flower measurements below to predict its species in real time using machine learning.</p>', unsafe_allow_html=True)
    
    # Check if we have a model
    model = st.session_state['trained_model']
    model_name = st.session_state['model_name']
    
    if model is None:
        st.warning("⚠️ No trained model found. A default K-Nearest Neighbors (KNN) model will be trained automatically for immediate use. You can also train custom models in the 'Model Training & Evaluation' tab.")
        # Train default KNN model
        X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
        y = df["species_id"]
        default_model = KNeighborsClassifier(n_neighbors=3)
        default_model.fit(X, y)
        st.session_state['trained_model'] = default_model
        st.session_state['model_name'] = "Default KNN (n_neighbors=3)"
        model = default_model
        model_name = "Default KNN (n_neighbors=3)"

    st.info(f"💡 Active Prediction Model: **{model_name}**")
    
    col1, col2 = st.columns([1, 1.2])
    
    with col1:
        st.markdown('<div class="card"><h4>Adjust Feature Sliders</h4>', unsafe_allow_html=True)
        
        # Means for default initialization
        defaults = df.mean().to_dict()
        
        sepal_len = st.slider("Sepal Length (cm)", 4.0, 8.0, float(round(defaults.get("sepal_length", 5.8), 1)), 0.1)
        sepal_wid = st.slider("Sepal Width (cm)", 2.0, 4.5, float(round(defaults.get("sepal_width", 3.0), 1)), 0.1)
        petal_len = st.slider("Petal Length (cm)", 1.0, 7.0, float(round(defaults.get("petal_length", 3.8), 1)), 0.1)
        petal_wid = st.slider("Petal Width (cm)", 0.1, 2.5, float(round(defaults.get("petal_width", 1.2), 1)), 0.1)
        
        btn_predict = st.button("Predict Species", type="primary", use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        if btn_predict:
            # Predict
            features = np.array([[sepal_len, sepal_wid, petal_len, petal_wid]])
            pred_id = model.predict(features)[0]
            pred_species = target_names[pred_id].capitalize()
            
            # Probability calculation
            has_proba = hasattr(model, "predict_proba")
            prob_dict = {}
            confidence = None
            
            if has_proba:
                probas = model.predict_proba(features)[0]
                confidence = probas[pred_id] * 100
                for idx, name in enumerate(target_names):
                    prob_dict[name.capitalize()] = probas[idx] * 100
            
            st.markdown(f'<div class="prediction-card">', unsafe_allow_html=True)
            st.markdown(f'<h2>Predicted Species: {pred_species}</h2>', unsafe_allow_html=True)
            if confidence is not None:
                st.markdown(f'<h3>Confidence: {confidence:.2f}%</h3>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Detailed probabilities
            if has_proba:
                st.markdown("#### Prediction Probabilities Breakdown")
                prob_df = pd.DataFrame({
                    "Species": list(prob_dict.keys()),
                    "Probability (%)": list(prob_dict.values())
                })
                st.dataframe(
                    prob_df.style.format({"Probability (%)": "{:.2f}%"})
                    .background_gradient(cmap="Blues", subset=["Probability (%)"]),
                    use_container_width=True,
                    hide_index=True
                )
        else:
            st.markdown(
                """
                <div style="text-align: center; padding: 4rem 2rem; border: 2px dashed #ddd; border-radius: 12px;">
                    <h3 style="color: #888;">Adjust the sliders on the left and click <b>Predict Species</b> to see results!</h3>
                </div>
                """,
                unsafe_allow_html=True
            )

# --- PAGE 2: DATASET EXPLORER & EDA ---
elif page == "📊 Dataset Explorer & EDA":
    st.markdown('<h1 class="main-title">Dataset Explorer & EDA</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Understand the characteristics, distribution, and relationship of the Iris flower features.</p>', unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["📋 Dataset Overview", "📈 Visualizations"])
    
    with tab1:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Samples", df.shape[0])
        with col2:
            st.metric("Total Features", df.shape[1] - 2) # excluding species and species_id
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())
            
        st.markdown("### Iris DataFrame View")
        st.dataframe(df.drop(columns=["species_id"]), use_container_width=True)
        
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("### Column Names & Types")
            dtypes_df = pd.DataFrame(df.dtypes.rename("Data Type")).astype(str)
            st.table(dtypes_df)
        with col_c2:
            st.markdown("### Summary Statistics")
            st.dataframe(df.describe().T, use_container_width=True)
            
    with tab2:
        viz_choice = st.selectbox(
            "Select Visualization Type",
            ["Pair Plot", "Correlation Heatmap", "Scatter Plot", "Histograms (Feature Distributions)", "Box Plot (Outliers & Ranges)"]
        )
        
        fig, ax = plt.subplots(figsize=(8, 5))
        
        if viz_choice == "Pair Plot":
            st.markdown("### Pair Plot")
            st.markdown("Visualizes pairwise relationships across the entire dataset colored by species.")
            # Pairplot returns a PairGrid, we handle it differently
            g = sns.pairplot(df.drop(columns=["species_id"]), hue="species", palette="husl")
            st.pyplot(g.fig)
            
        elif viz_choice == "Correlation Heatmap":
            st.markdown("### Correlation Heatmap")
            st.markdown("Displays the correlation coefficient between numeric attributes.")
            corr = df.drop(columns=["species", "species_id"]).corr()
            sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax, linewidths=0.5)
            st.pyplot(fig)
            
        elif viz_choice == "Scatter Plot":
            st.markdown("### Scatter Plot")
            x_var = st.selectbox("X Axis Feature", ["sepal_length", "sepal_width", "petal_length", "petal_width"], index=2)
            y_var = st.selectbox("Y Axis Feature", ["sepal_length", "sepal_width", "petal_length", "petal_width"], index=3)
            sns.scatterplot(data=df, x=x_var, y=y_var, hue="species", style="species", palette="Set1", s=100, ax=ax)
            ax.set_title(f"{x_var.replace('_', ' ').title()} vs {y_var.replace('_', ' ').title()}")
            st.pyplot(fig)
            
        elif viz_choice == "Histograms (Feature Distributions)":
            st.markdown("### Histograms")
            feat = st.selectbox("Select Feature to plot distribution", ["sepal_length", "sepal_width", "petal_length", "petal_width"])
            sns.histplot(data=df, x=feat, hue="species", kde=True, element="step", stat="density", common_norm=False, palette="muted", ax=ax)
            ax.set_title(f"Distribution of {feat.replace('_', ' ').title()}")
            st.pyplot(fig)
            
        elif viz_choice == "Box Plot (Outliers & Ranges)":
            st.markdown("### Box Plot")
            feat = st.selectbox("Select Feature for Box Plot", ["sepal_length", "sepal_width", "petal_length", "petal_width"])
            sns.boxplot(data=df, x="species", y=feat, palette="Pastel1", ax=ax)
            sns.stripplot(data=df, x="species", y=feat, color="black", alpha=0.3, size=4, ax=ax)
            ax.set_title(f"Boxplot of {feat.replace('_', ' ').title()} by Species")
            st.pyplot(fig)

# --- PAGE 3: MODEL TRAINING & EVALUATION ---
elif page == "⚙️ Model Training & Evaluation":
    st.markdown('<h1 class="main-title">Model Training & Evaluation</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Split the dataset, train classification models, and evaluate performance metrics.</p>', unsafe_allow_html=True)
    
    st.markdown("### 1. Data Preprocessing (80/20 Train/Test Split)")
    X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
    y = df["species_id"]
    
    test_size_pct = st.slider("Test Dataset Percentage (%)", 10, 50, 20, 5)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=(test_size_pct/100.0), random_state=42, stratify=y
    )
    
    st.write(f"**Training Set Size:** {X_train.shape[0]} samples | **Testing Set Size:** {X_test.shape[0]} samples")
    
    st.markdown("---")
    st.markdown("### 2. Model Selection & Hyperparameters")
    
    model_type = st.selectbox(
        "Select Machine Learning Algorithm",
        [
            "K-Nearest Neighbors (Recommended)",
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "Support Vector Machine"
        ]
    )
    
    # Configure hyperparams based on selected algorithm
    params = {}
    if model_type == "K-Nearest Neighbors (Recommended)":
        params["n_neighbors"] = st.slider("Number of Neighbors (K)", 1, 15, 3)
        clf = KNeighborsClassifier(n_neighbors=params["n_neighbors"])
        
    elif model_type == "Logistic Regression":
        params["C"] = st.number_input("Regularization Strength (C)", min_value=0.01, max_value=100.0, value=1.0)
        clf = LogisticRegression(C=params["C"], max_iter=200)
        
    elif model_type == "Decision Tree":
        params["max_depth"] = st.slider("Max Depth", 1, 10, 5)
        clf = DecisionTreeClassifier(max_depth=params["max_depth"], random_state=42)
        
    elif model_type == "Random Forest":
        params["n_estimators"] = st.slider("Number of Trees", 10, 200, 100, 10)
        params["max_depth"] = st.slider("Max Depth", 1, 10, 5)
        clf = RandomForestClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"], random_state=42)
        
    elif model_type == "Support Vector Machine":
        params["C"] = st.number_input("Regularization Parameter (C)", min_value=0.01, max_value=100.0, value=1.0)
        params["kernel"] = st.selectbox("Kernel type", ["linear", "poly", "rbf", "sigmoid"], index=2)
        clf = SVC(C=params["C"], kernel=params["kernel"], probability=True, random_state=42)
        
    btn_train = st.button("Train ML Model", type="primary")
    
    if btn_train:
        # Fit model
        clf.fit(X_train, y_train)
        
        # Predictions
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        
        # Save variables in session state
        st.session_state['trained_model'] = clf
        st.session_state['model_name'] = f"{model_type} ({str(params)})"
        
        st.success(f"🎉 Successfully trained **{model_type}**!")
        
        # Metrics Display
        col1, col2 = st.columns([1, 1.2])
        
        with col1:
            st.markdown("#### Performance Metrics")
            st.markdown(f"**Accuracy:** <span class='metric-value'>{acc*100:.2f}%</span>", unsafe_allow_html=True)
            
            # Detailed classification report details
            report_dict = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
            report_df = pd.DataFrame(report_dict).T.iloc[:-3] # Drop avg / summary rows for simple display
            st.dataframe(
                report_df.style.format("{:.2f}"),
                use_container_width=True
            )
            
        with col2:
            st.markdown("#### Confusion Matrix Heatmap")
            cm = confusion_matrix(y_test, y_pred)
            fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                        xticklabels=target_names, yticklabels=target_names, ax=ax_cm)
            ax_cm.set_xlabel("Predicted Label")
            ax_cm.set_ylabel("True Label")
            st.pyplot(fig_cm)
            
        # Joblib saving option
        st.markdown("### 3. Save Model to Disk")
        st.write("Serialize the current trained model to `models/iris_model.joblib` for persistent storage.")
        
        if st.button("Save Trained Model"):
            try:
                joblib.dump({'model': clf, 'name': st.session_state['model_name']}, MODEL_PATH)
                st.success(f"💾 Model saved successfully to `{MODEL_PATH}`!")
            except Exception as e:
                st.error(f"Error saving model: {e}")
