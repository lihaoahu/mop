"""Observation family for a mixed protocol: direction everywhere, strength on a few pairs.

Section 2.3 writes the strength protocol as ``y = x'u + e`` with ``e ~ Normal(0, phi_p)``
and the direction protocol as a Bernoulli response on the same linear predictor divided by
``sqrt(phi_p)``.  A design that records the direction of every comparison and the strength of
a few is neither family on its own; this class carries both, one mask marking the rows that
carry strength, and implements the derivatives ``mop.general_fit`` asks a response family for.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit

_ETA_CLIP = 30.0


@dataclass
class MixedResponse:
    """Direction on all rows, strength on the rows ``mask`` is True.

    ``phi_free`` is True because the strength rows involve the dispersion, which the
    binomial rows carry only through the ratio of utility difference to its square root.
    """

    mask: np.ndarray = field(default=None)
    name: str = "mixed"
    phi_free: bool = True

    @staticmethod
    def fitted_mean(eta):
        return expit(np.clip(eta, -_ETA_CLIP, _ETA_CLIP))

    def _strength(self, y):
        return self.mask[:, None]

    @staticmethod
    def _scaled(eta, phi):
        """The linear predictor divided by the execution scale, ``eta / sqrt(phi)``."""
        return np.clip(eta, -_ETA_CLIP, _ETA_CLIP) / np.sqrt(phi)

    def loglik(self, y, eta, omega, phi):
        y = np.asarray(y, float)
        eta = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
        g = -0.5 * np.log(2.0 * np.pi * phi / omega) - 0.5 * omega * (y - eta) ** 2 / phi
        u = self._scaled(eta, phi)
        b = omega * (y * u - np.logaddexp(0.0, u))
        return np.where(self._strength(y), g, b)

    def dloglik_deta(self, y, eta, omega, phi):
        y = np.asarray(y, float)
        eta = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
        g = omega * (y - eta) / phi
        u = self._scaled(eta, phi)
        b = omega * (y - expit(u)) / np.sqrt(phi)
        return np.where(self._strength(y), g, b)

    def dloglik_dphi(self, y, eta, omega, phi):
        y = np.asarray(y, float)
        eta = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
        g = -0.5 / phi + 0.5 * omega * (y - eta) ** 2 / phi ** 2
        u = self._scaled(eta, phi)
        b = -omega * (y - expit(u)) * u / (2.0 * phi)
        return np.where(self._strength(y), g, b)

    def d2loglik_deta2(self, y, eta, omega, phi):
        y = np.asarray(y, float)
        eta = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
        g = -omega / phi
        u = self._scaled(eta, phi)
        p = expit(u)
        b = -omega * p * (1.0 - p) / phi
        return np.where(self._strength(y), g, b)

    def d2loglik_deta_dphi(self, y, eta, omega, phi):
        y = np.asarray(y, float)
        eta = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
        g = -omega * (y - eta) / phi ** 2
        u = self._scaled(eta, phi)
        p = expit(u)
        b = omega * (-(y - p) / (2.0 * phi * np.sqrt(phi))
                     + p * (1.0 - p) * u / (2.0 * phi * np.sqrt(phi)))
        return np.where(self._strength(y), g, b)

    def d2loglik_dphi2(self, y, eta, omega, phi):
        y = np.asarray(y, float)
        eta = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
        g = 0.5 / phi ** 2 - omega * (y - eta) ** 2 / phi ** 3
        u = self._scaled(eta, phi)
        p = expit(u)
        b = omega * (u * ((y - p) - p * (1.0 - p) * u) / (4.0 * phi ** 2)
                     + (y - p) * u / (2.0 * phi ** 2))
        return np.where(self._strength(y), g, b)
