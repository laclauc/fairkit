from abc import ABC, abstractmethod

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import r2_score
from sklearn.utils import check_consistent_length
from sklearn.utils._param_validation import HasMethods
from sklearn.utils.validation import check_is_fitted


class _BasePostProcessingRegressor(RegressorMixin, BaseEstimator, ABC):
    """Shared base class for scikit-learn-compatible post-processing regressors."""

    __metadata_request__fit = {"s": True}

    _parameter_constraints: dict = {
        "model": [HasMethods(["fit", "predict"])],
    }

    def __init__(self, model) -> None:
        self.model = model

    @abstractmethod
    def _fit_post_processing(
        self,
        X,
        y: np.ndarray,
        y_pred: np.ndarray,
        s: np.ndarray,
    ) -> None:
        """Fit post-processing parameters from base predictions and sensitive attribute."""
        raise NotImplementedError

    def fit(self, X, y, s=None):
        """
        Fit the wrapped base regressor and the post-processing step.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Continuous target values.
        s : array-like of shape (n_samples,)
            Sensitive attribute values.

        Returns
        -------
        self
            Fitted post-processing estimator.
        """
        self._validate_params()
        if s is None:
            raise ValueError("Sensitive attribute `s` must be provided to fit().")
        check_consistent_length(X, y, s)

        y_arr = np.asarray(y, dtype=float).ravel()
        s_arr = np.asarray(s).ravel()

        self.model_ = clone(self.model).fit(X, y_arr)
        y_pred = np.asarray(self.model_.predict(X), dtype=float).ravel()
        self._fit_post_processing(X, y_arr, y_pred, s_arr)
        return self

    def predict_base(self, X) -> np.ndarray:
        """Predict with the fitted unconstrained base regressor."""
        check_is_fitted(self, "model_")
        return np.asarray(self.model_.predict(X), dtype=float).ravel()


class BaseAwarePostProcessingRegressor(_BasePostProcessingRegressor):
    """
    Base class for aware post-processing regression wrappers.

    Aware post-processors require the sensitive attribute ``s`` at both
    ``fit`` and ``predict`` time. To use inside a scikit-learn ``Pipeline``
    or ``GridSearchCV``, enable metadata routing via
    ``sklearn.set_config(enable_metadata_routing=True)``.
    """

    __metadata_request__predict = {"s": True}
    __metadata_request__score = {"s": True, "sample_weight": None}

    @abstractmethod
    def _predict_post_processing(
        self,
        X,
        y_pred: np.ndarray,
        s: np.ndarray,
    ) -> np.ndarray:
        """Adjust base predictions using test features and sensitive attributes."""
        raise NotImplementedError

    def predict(self, X, s=None) -> np.ndarray:
        """
        Predict fair outputs given features and sensitive attributes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        s : array-like of shape (n_samples,)
            Sensitive attribute values.

        Returns
        -------
        y_fair : np.ndarray of shape (n_samples,)
            Post-processed predictions.
        """
        check_is_fitted(self, "model_")
        if s is None:
            raise ValueError("Sensitive attribute `s` must be provided to predict().")
        check_consistent_length(X, s)

        s_arr = np.asarray(s).ravel()
        y_pred = np.asarray(self.model_.predict(X), dtype=float).ravel()
        return self._predict_post_processing(X, y_pred, s_arr)

    def score(self, X, y, s=None, sample_weight=None) -> float:
        """Return the coefficient of determination R^2 of the fair predictions."""
        y_pred = self.predict(X, s=s)
        return float(r2_score(y, y_pred, sample_weight=sample_weight))


class BaseUnawarePostProcessingRegressor(_BasePostProcessingRegressor):
    """
    Base class for unaware post-processing regression wrappers.

    Unaware post-processors require the sensitive attribute ``s`` only during
    ``fit``. At inference time, ``predict(X)`` and ``score(X, y)`` operate on
    ``X`` alone without observing ``s``. To pass ``s`` through a scikit-learn
    ``Pipeline`` or ``GridSearchCV`` during fitting, enable metadata routing via
    ``sklearn.set_config(enable_metadata_routing=True)``.
    """

    @abstractmethod
    def _predict_post_processing(
        self,
        X,
        y_pred: np.ndarray,
    ) -> np.ndarray:
        """Adjust base predictions using only test features and base predictions."""
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        """
        Predict fair outputs without observing the sensitive attribute.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        y_fair : np.ndarray of shape (n_samples,)
            Post-processed predictions.
        """
        check_is_fitted(self, "model_")
        y_pred = np.asarray(self.model_.predict(X), dtype=float).ravel()
        return self._predict_post_processing(X, y_pred)
