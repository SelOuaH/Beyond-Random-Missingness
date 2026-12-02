import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from importlib.machinery import SourceFileLoader
cfg = SourceFileLoader("cfg", str(Path(__file__).with_name("01_config.py"))).load_module()

from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor

class XGBImputer:
    def __init__(self, params, seed):
        self.params = dict(params)
        self.seed = int(seed)
        self.imputer = SimpleImputer(strategy="median")
        self.model = None
        self.feature_names = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.feature_names = list(X_train.columns)

        Xtr = self.imputer.fit_transform(X_train)
        Xv = self.imputer.transform(X_val) if X_val is not None else None

        params = dict(self.params)
        params["random_state"] = self.seed
        params["n_jobs"] = cfg.N_JOBS
        params["objective"] = "reg:squarederror"
        params["eval_metric"] = "mae"

        self.model = XGBRegressor(**params)

        fit_kwargs = {}
        if Xv is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(Xv, y_val)]
            fit_kwargs["verbose"] = False

        t0 = time.perf_counter()
        self.model.fit(Xtr, y_train, **fit_kwargs)
        train_seconds = time.perf_counter() - t0

        return train_seconds

    def predict(self, X):
        return self.model.predict(self.imputer.transform(X))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(path)

def parameter_space():
    return {
        "n_estimators": [200, 400, 600],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "min_child_weight": [1, 5],
        "reg_lambda": [1.0, 10.0],
        "gamma": [0.0, 0.1],
    }

def sample_configs(n_trials=20, seed=42):
    rng = np.random.default_rng(seed)
    space = parameter_space()
    keys = list(space.keys())
    seen = set()
    configs = []

    while len(configs) < n_trials:
        cfg_dict = {k: space[k][int(rng.integers(len(space[k])))] for k in keys}
        key = json.dumps(cfg_dict, sort_keys=True)
        if key not in seen:
            seen.add(key)
            configs.append(cfg_dict)
    return configs
