import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch (CPU + all CUDA devices).

    deterministic (config key ``deterministic``; off for every run of the study, for section-7
    investigations only): cuDNN deterministic and not autotuned, torch.use_deterministic_algorithms
    (warn_only: an op without a deterministic kernel warns instead of failing) and the cuBLAS
    workspace setting that deterministic cuBLAS needs (read when CUDA initialises, so call this
    before any CUDA work). False restores PyTorch's defaults, so a deterministic run does not leak
    into later runs in the same process. Neither branch draws random numbers.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(bool(deterministic), warn_only=True)
