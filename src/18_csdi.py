"""
CSDI adapter using PyPOTS' implementation inspired by the official
ermongroup/CSDI implementation.
"""

import random
import numpy as np

try:
    import torch
    from pypots.imputation import CSDI
except ImportError as exc:
    raise ImportError(
        "CSDI requires PyPOTS. Install it in the active environment, e.g. "
        "`pip install pypots`."
    ) from exc

MODEL_NAME = "CSDI"
EVAL_SAMPLING_TIMES = 5
TUNE_SAMPLING_TIMES = 1

def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def candidate_configs():
    return [
        {"n_layers": 2, "n_heads": 4, "n_channels": 32, "d_time_embedding": 64, "d_feature_embedding": 16, "d_diffusion_embedding": 64, "n_diffusion_steps": 20, "target_strategy": "random", "batch_size": 8},
        {"n_layers": 2, "n_heads": 4, "n_channels": 64, "d_time_embedding": 64, "d_feature_embedding": 16, "d_diffusion_embedding": 64, "n_diffusion_steps": 20, "target_strategy": "random", "batch_size": 8},
        {"n_layers": 3, "n_heads": 4, "n_channels": 32, "d_time_embedding": 128, "d_feature_embedding": 16, "d_diffusion_embedding": 128, "n_diffusion_steps": 50, "target_strategy": "random", "batch_size": 8},
        {"n_layers": 2, "n_heads": 4, "n_channels": 32, "d_time_embedding": 64, "d_feature_embedding": 16, "d_diffusion_embedding": 64, "n_diffusion_steps": 50, "target_strategy": "mix", "batch_size": 8},
    ]

def build_model(n_steps, params, seed, saving_path=None):
    set_seed(seed)
    return CSDI(
        n_steps=int(n_steps),
        n_features=1,
        n_layers=int(params["n_layers"]),
        n_heads=int(params["n_heads"]),
        n_channels=int(params["n_channels"]),
        d_time_embedding=int(params["d_time_embedding"]),
        d_feature_embedding=int(params["d_feature_embedding"]),
        d_diffusion_embedding=int(params["d_diffusion_embedding"]),
        n_diffusion_steps=int(params.get("n_diffusion_steps", 20)),
        target_strategy=str(params.get("target_strategy", "random")),
        is_unconditional=False,
        schedule=str(params.get("schedule", "quad")),
        beta_start=float(params.get("beta_start", 0.0001)),
        beta_end=float(params.get("beta_end", 0.5)),
        batch_size=int(params.get("batch_size", 8)),
        epochs=int(params.get("epochs", 35)),
        patience=int(params.get("patience", 7)),
        num_workers=0,
        device=None,
        saving_path=str(saving_path) if saving_path else None,
        model_saving_strategy="best" if saving_path else None,
        verbose=False,
    )
