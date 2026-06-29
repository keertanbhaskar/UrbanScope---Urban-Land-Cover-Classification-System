"""
UrbanScope ML Pipeline — centralized training, evaluation, and inference logic.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle, os

# ── State ──────────────────────────────────────────────────────────────────────
state = {
    "models": {},
    "scalers": {},          # per-model scalers (KNN, SVM need scaling)
    "X_test": None,
    "y_test": None,
    "feature_names": [],
    "class_labels": [],
    "accuracies": {},
    "best_model": "",
    "total_samples": 0,
    "feature_importance": {},
    "classification_reports": {},
    "trained": False,
}

SCALE_MODELS = {"KNN", "SVM"}   # models that benefit from feature scaling

# ── Data Loading ───────────────────────────────────────────────────────────────
def load_dataset(path: str) -> tuple[pd.DataFrame, int]:
    df = pd.read_csv(path)
    df = df.dropna()
    if "class" not in df.columns:
        raise ValueError("Dataset must contain a 'class' column.")
    return df, len(df)


def prepare_data(df: pd.DataFrame):
    X = df.drop("class", axis=1)
    y = df["class"]
    feature_names = X.columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, feature_names


# ── Training ───────────────────────────────────────────────────────────────────
def train(df: pd.DataFrame):
    X_train, X_test, y_train, y_test, feature_names = prepare_data(df)

    model_defs = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN":           KNeighborsClassifier(n_neighbors=5),
        "SVM":           SVC(kernel="rbf", random_state=42, probability=True),
    }

    trained_models, scalers, accuracies, feat_imp, cls_reports = {}, {}, {}, {}, {}
    best_acc, best_name = 0, ""

    for name, clf in model_defs.items():
        Xtr, Xte = X_train.values, X_test.values

        if name in SCALE_MODELS:
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(Xtr)
            Xte = scaler.transform(Xte)
            scalers[name] = scaler

        clf.fit(Xtr, y_train)
        y_pred = clf.predict(Xte)
        acc = accuracy_score(y_test, y_pred)

        trained_models[name] = clf
        accuracies[name] = acc
        cls_reports[name] = classification_report(y_test, y_pred, output_dict=True)

        if hasattr(clf, "feature_importances_"):
            feat_imp[name] = dict(zip(feature_names, clf.feature_importances_.tolist()))

        if acc > best_acc:
            best_acc, best_name = acc, name

    # persist best model
    os.makedirs("saved_models", exist_ok=True)
    with open("saved_models/best_model.pkl", "wb") as f:
        pickle.dump(trained_models[best_name], f)

    # update global state
    state.update({
        "models": trained_models,
        "scalers": scalers,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
        "class_labels": sorted(y_test.unique().tolist()),
        "accuracies": accuracies,
        "best_model": best_name,
        "feature_importance": feat_imp,
        "classification_reports": cls_reports,
        "trained": True,
    })

    return state


# ── Inference ──────────────────────────────────────────────────────────────────
def predict_single(model_name: str, feature_values: list) -> str:
    clf = state["models"][model_name]
    X = np.array(feature_values).reshape(1, -1)
    if model_name in state["scalers"]:
        X = state["scalers"][model_name].transform(X)
    return str(clf.predict(X)[0])


def predict_all_models(feature_values: list) -> dict:
    return {name: predict_single(name, feature_values) for name in state["models"]}


# ── Analytics ─────────────────────────────────────────────────────────────────
def get_confusion_matrix(model_name: str) -> dict:
    clf = state["models"][model_name]
    X = state["X_test"].values
    if model_name in state["scalers"]:
        X = state["scalers"][model_name].transform(X)
    y_pred = clf.predict(X)
    cm = confusion_matrix(state["y_test"], y_pred, labels=state["class_labels"])
    return {"matrix": cm.tolist(), "labels": state["class_labels"]}


# ── Insights ──────────────────────────────────────────────────────────────────
MODEL_NOTES = {
    "Decision Tree":  "Fast and interpretable but prone to overfitting on noisy data.",
    "Random Forest":  "Ensemble of trees — handles noise and class imbalance well.",
    "KNN":            "Instance-based; sensitive to feature scale and high dimensions.",
    "SVM":            "Effective in high-dimensional spaces; slower on large datasets.",
}

def generate_insights() -> list:
    accs = state["accuracies"]
    if not accs:
        return []

    sorted_models = sorted(accs.items(), key=lambda x: x[1], reverse=True)
    best_name, best_acc   = sorted_models[0]
    worst_name, worst_acc = sorted_models[-1]
    gap = round((best_acc - worst_acc) * 100, 1)

    insights = [
        {
            "type": "best",
            "icon": "fa-trophy",
            "title": f"Best Model: {best_name}",
            "body": f"Achieved {round(best_acc*100,1)}% accuracy. {MODEL_NOTES[best_name]}",
        },
        {
            "type": "worst",
            "icon": "fa-exclamation-triangle",
            "title": f"Weakest Model: {worst_name}",
            "body": f"Scored {round(worst_acc*100,1)}%. {MODEL_NOTES[worst_name]}",
        },
        {
            "type": "gap",
            "icon": "fa-chart-line",
            "title": "Performance Gap",
            "body": f"A {gap}% spread between best and worst model suggests {'high' if gap > 10 else 'moderate'} variance across algorithms.",
        },
    ]

    # KNN-specific note
    if "KNN" in accs and accs["KNN"] < accs.get("Random Forest", 1):
        insights.append({
            "type": "info",
            "icon": "fa-info-circle",
            "title": "KNN Observation",
            "body": "KNN underperforms here likely due to high-dimensional spectral features — distance metrics lose meaning in many dimensions.",
        })

    # SVM note
    if "SVM" in accs and accs["SVM"] < accs.get("Random Forest", 1):
        insights.append({
            "type": "info",
            "icon": "fa-info-circle",
            "title": "SVM Observation",
            "body": "SVM with RBF kernel is competitive but may need hyperparameter tuning (C, gamma) to match ensemble methods.",
        })

    return insights
