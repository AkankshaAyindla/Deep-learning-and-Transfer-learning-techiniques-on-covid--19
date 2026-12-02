import numpy as np

from src.data import CLASSES
from src.model import build_transfer_model


def test_build_mobilenetv2():
    model = build_transfer_model(base="mobilenetv2", input_shape=(64, 64, 3))
    assert model.output_shape == (None, len(CLASSES))
    # base is frozen, head is trainable
    assert model.layers[1].trainable is False


def test_build_resnet50():
    model = build_transfer_model(base="resnet50", input_shape=(64, 64, 3))
    assert model.output_shape == (None, len(CLASSES))


def test_build_unknown_base():
    import pytest
    with pytest.raises(ValueError):
        build_transfer_model(base="vgg99", input_shape=(64, 64, 3))


def test_predict_shape_and_softmax():
    model = build_transfer_model(base="mobilenetv2", input_shape=(64, 64, 3))
    x = np.random.rand(2, 64, 64, 3).astype("float32")
    probs = model.predict(x, verbose=0)
    assert probs.shape == (2, len(CLASSES))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
