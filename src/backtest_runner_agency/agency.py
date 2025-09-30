"""BacktestRunnerAgency orchestrator."""

from __future__ import annotations

from head_agency.agency import HeadAgency, HeadAgencyConfig


BacktestRunnerAgencyConfig = HeadAgencyConfig


class BacktestRunnerAgency(HeadAgency):
    """Alias of ``HeadAgency`` for backtest runner workflows."""


__all__ = ["BacktestRunnerAgency", "BacktestRunnerAgencyConfig"]
