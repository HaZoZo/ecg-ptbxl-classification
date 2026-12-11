"""Small helpers shared by all notebooks."""
import os
import random
import sys

import numpy as np

from .config import SEED


def set_seed(seed: int = SEED):
    """Fix every random generator in use (Python, NumPy, and TensorFlow / PyTorch
    if the notebook has imported them). Call it AFTER `import tensorflow`."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if "tensorflow" in sys.modules:
        import tensorflow as tf
        tf.random.set_seed(seed)
    if "torch" in sys.modules:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
