from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch import nn, optim

import fma_utils
from MusicClassifier import MusicClassifier
from utils import (
    create_model,
    evaluate_model,
    get_data_loaders,
    get_splits,
    preprocess_splits,
    train_model,
)

SAVED_MODEL = Path(__file__).parents[1] / "models" / "small_genre_prediction_model.pth"


def test_saved_model_loads_into_classifier() -> None:
    state = torch.load(SAVED_MODEL, weights_only=True)
    hidden_size, input_size = state["fc1.weight"].shape
    num_classes = state["fc2.weight"].shape[0]
    MusicClassifier(input_size, hidden_size, num_classes).load_state_dict(state)


def test_pipeline_runs_on_synthetic_fma_data(tmp_path: Path) -> None:
    """Mirrors results.ipynb on made-up data shaped like the FMA metadata."""
    track_ids = pd.Index(range(40), name="track_id")
    tracks = pd.DataFrame(
        {
            ("set", "subset"): pd.Categorical(
                ["small", "medium"] * 20,
                categories=["small", "medium", "large"],
                ordered=True,
            ),
            ("set", "split"): ["training"] * 28 + ["validation"] * 4 + ["test"] * 8,
            ("track", "genre_top"): ["Rock", "Rock", "Pop", "Pop"] * 10,
        },
        index=track_ids,
    )
    columns = pd.MultiIndex.from_product(
        [["mfcc", "zcr"], ["mean", "std"], ["01", "02"]],
        names=["feature", "statistics", "number"],
    )
    rng = np.random.default_rng(0)
    features_csv = tmp_path / "features.csv"
    pd.DataFrame(
        rng.standard_normal((len(track_ids), len(columns))),
        index=track_ids,
        columns=columns,
    ).to_csv(features_csv)
    features = fma_utils.load(str(features_csv))

    x_train, x_test, y_train, y_test = get_splits("small", tracks, features, ["mfcc"])
    assert (len(x_train), len(x_test), x_train.shape[1]) == (14, 4, 4)

    label_encoder = LabelEncoder()
    tensors = preprocess_splits(x_train, x_test, y_train, y_test, label_encoder)
    train_loader, test_loader = get_data_loaders(*tensors, batch_size=4)
    model = create_model(input_size=4, hidden_size=8, num_classes=2)
    train_model(
        model,
        train_loader,
        nn.CrossEntropyLoss(),
        optim.Adam(model.parameters()),
        num_epochs=1,
    )
    accuracy, results = evaluate_model(model, test_loader, label_encoder)

    assert 0 <= accuracy <= 1
    assert len(results) == len(test_loader)
