"""The models compared in this study."""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42


def full_data_models():
    """Models trained on the full, imbalanced training set (2026 study)."""
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
        "Random forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
        "Gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=400, max_leaf_nodes=31, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
            random_state=SEED),
    }


def paper_2019_models():
    """The seven classifiers of the 2019 paper. XGBoost is replaced by
    scikit-learn's gradient boosting so the script needs no extra install;
    notebooks/02_xgboost.ipynb runs the real XGBoost."""
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "LDA": LinearDiscriminantAnalysis(),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "CART": DecisionTreeClassifier(random_state=SEED),
        "SVM": make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)),
        "RF": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
        "GB": HistGradientBoostingClassifier(random_state=SEED),
    }
