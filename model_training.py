import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score


def train_and_evaluate_models(df):
    """
    Trains 4 ML models on the real dataset:
      1. Linear Regression
      2. Decision Tree Regressor
      3. Random Forest Regressor
      4. Support Vector Regression (SVR) — trained on scaled subset for performance

    Automatically selects and returns the best model based on R² score.
    """

    X = df[['velocity', 'angle', 'gravity', 'mass']]
    y = df['range']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = {}

    # ── 1. Linear Regression ─────────────────────────────────────────────────
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    _register(results, "Linear Regression", lr, X_test, y_test)

    # ── 2. Decision Tree ─────────────────────────────────────────────────────
    dt = DecisionTreeRegressor(random_state=42, max_depth=None)
    dt.fit(X_train, y_train)
    _register(results, "Decision Tree", dt, X_test, y_test)

    # ── 3. Random Forest ─────────────────────────────────────────────────────
    rf = RandomForestRegressor(
        n_estimators=100, random_state=42,
        max_depth=None, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    _register(results, "Random Forest", rf, X_test, y_test)

    # ── 4. SVR (pipeline with scaling, trained on capped subset for speed) ───
    SVR_CAP = 2000   # keep app responsive — SVR is O(n²)
    X_svr = X_train.iloc[:SVR_CAP]
    y_svr = y_train.iloc[:SVR_CAP]
    svr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svr",    SVR(kernel="rbf", C=500, epsilon=5))
    ])
    svr_pipe.fit(X_svr, y_svr)
    _register(results, "SVR", svr_pipe, X_test, y_test)

    # ── Pick winner ──────────────────────────────────────────────────────────
    best_name  = max(results, key=lambda k: results[k]['r2'])
    best_model = results[best_name]['model']
    best_r2    = results[best_name]['r2']

    return best_model, best_name, best_r2, results


def _register(results, name, model, X_test, y_test):
    """Helper: evaluate model and store metrics."""
    pred = model.predict(X_test)
    mse  = mean_squared_error(y_test, pred)
    results[name] = {
        'model': model,
        'r2':    r2_score(y_test, pred),
        'mse':   mse,
        'rmse':  np.sqrt(mse)
    }
