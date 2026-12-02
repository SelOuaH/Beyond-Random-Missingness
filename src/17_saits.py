"""
SAITS adapter using the PyPOTS implementation inspired by the official SAITS
repository.
"""

import random
import numpy as np

try:
    import torch
    from pypots.imputation import SAITS
except ImportError as exc:
    raise ImportError(
        "SAITS requires PyPOTS. Install it in the active environment, e.g. "
        "`pip install pypots`."
    ) from exc

MODEL_NAME = "SAITS"

def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def candidate_configs():
    return [
        {"n_layers": 1, "d_model": 64, "n_heads": 4, "d_k": 16, "d_v": 16, "d_ffn": 128, "dropout": 0.10, "batch_size": 16},
        {"n_layers": 2, "d_model": 64, "n_heads": 4, "d_k": 16, "d_v": 16, "d_ffn": 128, "dropout": 0.10, "batch_size": 16},
        {"n_layers": 1, "d_model": 128, "n_heads": 4, "d_k": 32, "d_v": 32, "d_ffn": 256, "dropout": 0.10, "batch_size": 16},
        {"n_layers": 2, "d_model": 128, "n_heads": 4, "d_k": 32, "d_v": 32, "d_ffn": 256, "dropout": 0.10, "batch_size": 16},
        {"n_layers": 2, "d_model": 64, "n_heads": 4, "d_k": 16, "d_v": 16, "d_ffn": 256, "dropout": 0.20, "batch_size": 16},
        {"n_layers": 2, "d_model": 128, "n_heads": 8, "d_k": 16, "d_v": 16, "d_ffn": 256, "dropout": 0.20, "batch_size": 16},
    ]

def build_model(n_steps, params, seed, saving_path=None):
    set_seed(seed)
    return SAITS(
        n_steps=int(n_steps),
        n_features=1,
        n_layers=int(params["n_layers"]),
        d_model=int(params["d_model"]),
        n_heads=int(params["n_heads"]),
        d_k=int(params["d_k"]),
        d_v=int(params["d_v"]),
        d_ffn=int(params["d_ffn"]),
        dropout=float(params.get("dropout", 0.1)),
        attn_dropout=float(params.get("attn_dropout", 0.0)),
        diagonal_attention_mask=True,
        ORT_weight=1,
        MIT_weight=1,
        batch_size=int(params.get("batch_size", 16)),
        epochs=int(params.get("epochs", 60)),
        patience=int(params.get("patience", 10)),
        num_workers=0,
        device=None,
        saving_path=str(saving_path) if saving_path else None,
        model_saving_strategy="best" if saving_path else None,
        verbose=False,
    )
