"""
Centralized configuration for Recruit Restaurant Forecasting & Stochastic Operations.
All default economic parameters, simulation defaults, and visual design tokens live here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    # Paths
    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    data_dir: str = os.path.join(base_dir, "data")
    notebook_out_dir: str = os.path.join(base_dir, "outputs_v7_all_stores")

    # Simulation & Pipeline defaults
    default_n_stores: int = 829
    default_n_days: int = 180
    default_walkin_frac: float = 0.35
    default_seed: int = 42
    n_scenarios: int = 100
    alpha_target: float = 0.20  # 80% target coverage
    aci_gamma: float = 0.05

    # Default Unit Economics (VND)
    default_order_rate: float = 0.75
    default_cu_underage: float = 90_000.0
    default_co_overage: float = 50_000.0

    # Default Staffing Parameters (VND)
    default_guests_per_staff: int = 15
    default_wage_fixed: float = 250_000.0
    default_wage_callin: float = 400_000.0
    default_penalty_under: float = 600_000.0
    default_cvar_lambda: float = 0.20
    cvar_alpha: float = 0.90
    min_staff: int = 2
    max_callin: int = 2

    # Visual Design Tokens
    bg_canvas: str = "#F4F6F9"
    bg_card: str = "#FFFFFF"
    bg_sidebar: str = "#13233A"
    primary_blue: str = "#0B5FA5"
    actual_amber: str = "#B45309"
    interval_fill: str = "#D6E8F7"
    ink_primary: str = "#0F172A"
    ink_muted: str = "#475569"
    border_color: str = "#E2E8F0"
    success_green: str = "#15803D"
    warning_amber: str = "#D97706"


CFG = AppConfig()
LAMBDA_GRID = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
