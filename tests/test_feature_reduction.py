"""Regression tests for context-dependent SurvivalPFN feature reduction."""

import numpy as np
import pytest
import torch

from survivalpfn.models import InContextModel, TabDPTLongContextModel
from survivalpfn.survival_estimator import SurvivalEstimator


@pytest.fixture
def estimator() -> SurvivalEstimator:
    """Build a small real model with the release checkpoint's feature capacity."""
    torch.manual_seed(42)
    nbins = 7
    model = InContextModel(
        model=TabDPTLongContextModel(
            dropout=0.0,
            n_out=10,
            nhead=2,
            nhid=16,
            ninp=8,
            nlayers=1,
            num_features=100,
            nbins=nbins,
        ),
        model_config={"model": {"max_num_features": 100, "nbins": nbins}},
        query_strategy="both",
        time_transform="lognormal",
    )
    return SurvivalEstimator(device="cpu", model_path=None, icl_model=model)


@pytest.mark.parametrize(
    ("n_context", "n_features", "expected_dim"),
    [(2, 115, 1), (50, 115, 49), (99, 115, 98), (100, 115, 99), (50, 99, 99)],
)
def test_feature_reduction_predicts_with_valid_dimensions(
    estimator: SurvivalEstimator, n_context: int, n_features: int, expected_dim: int
) -> None:
    """Short, wide contexts produce finite curves using the same query transform."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(n_context + 3, n_features)).astype(np.float32)
    if n_features > 99:
        X[0, 0] = np.nan
        X[n_context, 1] = np.nan
    estimator.fit(
        X=X[:n_context],
        T=np.linspace(1.0, 5.0, n_context, dtype=np.float32),
        delta=np.ones(n_context, dtype=np.float32),
    )

    assert estimator.X_train.shape == (n_context, expected_dim)
    np.testing.assert_allclose(
        estimator._transform_query_features(X[:n_context]), estimator.X_train, rtol=1e-5, atol=1e-5
    )
    survival = estimator.predict_event_distribution(X[n_context:]).survival_function(torch.linspace(0.0, 10.0, 20))
    assert survival.shape == (3, 20)
    assert torch.isfinite(survival).all()
    assert ((survival >= 0.0) & (survival <= 1.0)).all()
    assert (torch.diff(survival, dim=-1) <= 1e-6).all()


def test_feature_reduction_refits_for_each_context(estimator: SurvivalEstimator) -> None:
    """Changing context sizes and feature widths replaces fitted preprocessing."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(101, 115)).astype(np.float32)
    T = np.linspace(1.0, 5.0, 100, dtype=np.float32)
    delta = np.ones(100, dtype=np.float32)

    for n_context, expected_dim in [(50, 49), (100, 99), (50, 49)]:
        estimator.fit(X=X[:n_context], T=T[:n_context], delta=delta[:n_context])
        assert estimator.X_train.shape == (n_context, expected_dim)
        assert np.isfinite(estimator.predict_event_time(X[-1:])).all()

    estimator.fit(X=X[:50, :99], T=T[:50], delta=delta[:50])
    np.testing.assert_array_equal(estimator.X_train, X[:50, :99])
    assert estimator.x_dim_imputer is None
    np.testing.assert_array_equal(estimator.x_dim_transformer.transform(X[-1:, :99]), X[-1:, :99])
    assert np.isfinite(estimator.predict_event_time(X[-1:, :99])).all()


def test_feature_reduction_imputes_before_selecting_dimensions(estimator: SurvivalEstimator) -> None:
    """Empty columns removed by imputation also constrain the SVD component count."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(10, 115)).astype(np.float32)
    X[:, 3:] = np.nan
    with pytest.warns(UserWarning, match="Skipping features without any observed values"):
        estimator.fit(X=X, T=np.linspace(1.0, 5.0, 10, dtype=np.float32), delta=np.ones(10, dtype=np.float32))
    assert estimator.X_train.shape == (10, 2)
    assert np.isfinite(estimator.predict_event_time(X[:1])).all()


def test_feature_reduction_rejects_single_row_context(estimator: SurvivalEstimator) -> None:
    """ARPACK cannot extract a positive number of components from one row."""
    with pytest.raises(ValueError, match="at least two context rows"):
        estimator.fit(X=np.ones((1, 115)), T=np.ones(1), delta=np.ones(1))
