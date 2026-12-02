"""
BRITS adapter using the PyPOTS implementation.
"""

import random
import numpy as np

try:
    import torch
    from pypots.imputation import BRITS
except ImportError as exc:
    raise ImportError(
        "BRITS requires PyPOTS. Install it in the active environment, e.g. "
        "`pip install pypots`."
    ) from exc

MODEL_NAME = "BRITS"

def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def candidate_configs():
    return [
        {"rnn_hidden_size": 32, "batch_size": 32},
        {"rnn_hidden_size": 64, "batch_size": 32},
        {"rnn_hidden_size": 128, "batch_size": 32},
        {"rnn_hidden_size": 32, "batch_size": 64},
        {"rnn_hidden_size": 64, "batch_size": 64},
        {"rnn_hidden_size": 128, "batch_size": 64},
    ]

def build_model(n_steps, params, seed, saving_path=None):
    set_seed(seed)
    return BRITS(
        n_steps=int(n_steps),
        n_features=1,
        rnn_hidden_size=int(params["rnn_hidden_size"]),
        batch_size=int(params.get("batch_size", 32)),
        epochs=int(params.get("epochs", 60)),
        patience=int(params.get("patience", 10)),
        num_workers=0,
        device=None,
        saving_path=str(saving_path) if saving_path else None,
        model_saving_strategy="best" if saving_path else None,
        verbose=False,
    )
