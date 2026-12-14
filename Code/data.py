"""
Loading and splitting of Fashion-MNIST (Xiao, Rasul and Vollgraf, 2017).

The data are the four gzip files of the official repository,
https://github.com/zalandoresearch/fashion-mnist. They are downloaded once into data/ and checked
against the published MD5 sums every time they are read.

How the 70 000 images are used:

    60 000 training images
        50 000 "fit" images         -> learning curves, epochs, pixel-shuffle experiment
            10 000 of these         -> 5-fold cross-validation for the hyperparameters
        10 000 "validation" images  -> epoch selection and diagnostic curves
    10 000 test images              -> final scoring, then illustration of saved errors

LLM-assisted
------------
Code level 4. Claude Code wrote this module. Tested in tests/test_data.py.
"""

import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

URL = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
FOLDER = Path(__file__).resolve().parent.parent / "data"
MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
UPPER_BODY = [0, 2, 4, 6]  # T-shirt/top, pullover, coat and shirt: the classes that look alike

SEED = 2026
N_VALIDATION = 10_000
N_TUNING = 10_000


def _read(name, header_bytes):
    """The bytes of one file after its header, downloaded if missing and checked against MD5.

    LLM-assisted: Claude Code wrote this function.
    """
    path = FOLDER / name
    if not path.exists():
        FOLDER.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL + name, path)
    if hashlib.md5(path.read_bytes()).hexdigest() != MD5[name]:
        raise ValueError(f"{path} does not match the published checksum; delete it and try again")
    with gzip.open(path) as file:
        return np.frombuffer(file.read(), dtype=np.uint8, offset=header_bytes)


def _load(prefix):
    """Images as rows of 784 pixels scaled to [0, 1], and integer labels 0-9.

    LLM-assisted: Claude Code wrote this function.
    """
    images = _read(f"{prefix}-images-idx3-ubyte.gz", 16).reshape(-1, 784) / 255.0
    labels = _read(f"{prefix}-labels-idx1-ubyte.gz", 8).astype(int)
    return images, labels


def load_train():
    """The 60 000 training images and labels.

    LLM-assisted: Claude Code wrote this function.
    """
    return _load("train")


def load_test():
    """Official test set for final scoring and for displaying saved mistakes.

    LLM-assisted: Claude Code wrote this function.
    """
    return _load("t10k")


def fit_validation(seed=SEED):
    """Stratified split of the training images: X_fit, X_val, y_fit, y_val (50 000 and 10 000).

    LLM-assisted: Claude Code wrote this function.
    """
    X, y = load_train()
    return train_test_split(X, y, test_size=N_VALIDATION, stratify=y, random_state=seed)


def tuning_subset(seed=SEED):
    """10 000 of the fit images, 1000 per class, for the cross-validated hyperparameter search.

    LLM-assisted: Claude Code wrote this function.
    """
    X_fit, _, y_fit, _ = fit_validation(seed)
    X, _, y, _ = train_test_split(X_fit, y_fit, train_size=N_TUNING, stratify=y_fit, random_state=seed)
    return X, y


def shuffle_pixels(X, seed=SEED):
    """Reorder the 784 pixels with one fixed random permutation, the same for every image.

    Every pixel keeps its values, so a model that treats the pixels as an unordered list of
    features sees the same problem. Only the neighbourhood structure of the image is destroyed.

    LLM-assisted: Claude Code wrote this function.
    """
    return X[:, np.random.default_rng(seed).permutation(X.shape[1])]
