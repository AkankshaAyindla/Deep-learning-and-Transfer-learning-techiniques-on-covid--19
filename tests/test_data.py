import numpy as np

from src.data import CLASSES, generate_synthetic_image, synthetic_dataset


def test_classes():
    assert CLASSES == ["COVID", "Normal", "Viral Pneumonia"]


def test_generate_synthetic_image_shape_and_range():
    img = generate_synthetic_image("COVID", img_size=64)
    assert img.shape == (64, 64, 3)
    assert img.dtype == np.uint8
    assert img.min() >= 0 and img.max() <= 255


def test_generate_synthetic_image_deterministic_with_seed():
    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    a = generate_synthetic_image("Normal", img_size=64, rng=rng1)
    b = generate_synthetic_image("Normal", img_size=64, rng=rng2)
    assert np.array_equal(a, b)


def test_generate_synthetic_image_unknown_label():
    import pytest
    with pytest.raises(ValueError):
        generate_synthetic_image("Flu", img_size=64)


def test_synthetic_dataset_balanced():
    (x_train, y_train), (x_test, y_test) = synthetic_dataset(
        n_train=30, n_test=12, img_size=64, seed=1)
    assert x_train.shape == (30, 64, 64, 3)
    assert x_test.shape == (12, 64, 64, 3)
    assert set(y_train.tolist()) == {0, 1, 2}
    assert x_train.max() <= 1.0 and x_train.min() >= 0.0
