"""Closed failure surface for the private Gate 1 model layer."""

from __future__ import annotations

from enum import StrEnum
from functools import wraps
from typing import Callable, ParamSpec, TypeVar


class ModelFailureCode(StrEnum):
    STOP_CONTRACT_BINDING = "STOP_CONTRACT_BINDING"
    STOP_NUMERICAL_ENVIRONMENT = "STOP_NUMERICAL_ENVIRONMENT"
    STOP_NUMERICAL_CONTRACT = "STOP_NUMERICAL_CONTRACT"
    STOP_STRUCTURAL_CONTRACT = "STOP_STRUCTURAL_CONTRACT"
    STOP_SPLIT_OR_CROSSFIT_LEAKAGE = "STOP_SPLIT_OR_CROSSFIT_LEAKAGE"
    STOP_DEVELOPMENT_M_FRAME_DRIFT = "STOP_DEVELOPMENT_M_FRAME_DRIFT"
    STOP_CALIBRATION_NO_RULE = "STOP_CALIBRATION_NO_RULE"
    STOP_PREOUTCOME_SUPPORT = "STOP_PREOUTCOME_SUPPORT"


class ModelContractError(RuntimeError):
    """Internal exception carrying only a closed failure code outward."""

    def __init__(self, code: ModelFailureCode):
        super().__init__(code.value)
        self.code = code


def require(condition: bool, code: ModelFailureCode) -> None:
    if not condition:
        raise ModelContractError(code) from None


_P = ParamSpec("_P")
_R = TypeVar("_R")


def closed_entry(
    default_code: ModelFailureCode,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Convert every ordinary implementation exception to a closed code."""

    def decorate(function: Callable[_P, _R]) -> Callable[_P, _R]:
        @wraps(function)
        def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            try:
                return function(*args, **kwargs)
            except ModelContractError:
                raise
            except Exception:
                raise ModelContractError(default_code) from None

        return wrapped

    return decorate
