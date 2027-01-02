"""
Genre-Specific & Store-Size-Tier Economics for Recruit Restaurant Operations.

Addresses team feedback:
- Replaces one-size-fits-all fish menu assumptions with genre-specific menu,
  pricing, attach rate, and 1-day vs 2-day perishability profiles.
- Classifies stores into 3 size tiers (Nhỏ / Trung bình / Lớn) based on historical
  average visitors to scale daily budget and cold-storage capacity realistically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GenreProfile:
    label_vi: str
    item_1d_name: str
    item_2d_name: str
    price: float
    cost: float
    attach_rate: float
    share_2d: float


GENRE_PROFILES: Dict[str, GenreProfile] = {
    "Izakaya": GenreProfile("Izakaya (Quán nhậu Nhật)", "Hải sản tươi / Sashimi", "Món nướng / Lẩu ướp", 140_000.0, 50_000.0, 0.80, 0.40),
    "Japanese food": GenreProfile("Ẩm thực Nhật", "Cá sống / Sushi", "Cá kho / Món nấu 2 ngày", 145_000.0, 52_000.0, 0.85, 0.40),
    "Dining bar": GenreProfile("Dining Bar", "Tapas / Hải sản tươi", "Sốt & Món áp chảo", 150_000.0, 52_000.0, 0.75, 0.45),
    "Cafe": GenreProfile("Cafe / Trà & Bánh", "Sữa tươi & Bánh trong ngày", "Bánh lạnh / Cốt pha chế 2 ngày", 65_000.0, 22_000.0, 0.90, 0.55),
    "Italian/French": GenreProfile("Ẩm thực Ý / Pháp", "Salad / Hải sản tươi", "Pasta / Sốt hầm 2 ngày", 190_000.0, 68_000.0, 0.78, 0.50),
    "Yakiniku/Korean food": GenreProfile("Nướng Yakiniku / Hàn Quốc", "Thịt tươi cắt trong ngày", "Thịt ướp & Kimchi 2 ngày", 165_000.0, 60_000.0, 0.85, 0.55),
    "Okonomiyaki/Monja/Teppanyaki": GenreProfile("Teppanyaki / Bánh xèo Nhật", "Hải sản / Rau tươi", "Bột & Thịt ướp 2 ngày", 125_000.0, 44_000.0, 0.82, 0.50),
    "Bar/Cocktail": GenreProfile("Bar / Cocktail", "Đồ nhắm tươi", "Nguyên liệu pha chế 2 ngày", 115_000.0, 36_000.0, 0.65, 0.70),
    "Creative cuisine": GenreProfile("Ẩm thực Sáng tạo", "Món tươi theo ngày", "Nguyên liệu sơ chế 2 ngày", 175_000.0, 62_000.0, 0.80, 0.48),
    "Other": GenreProfile("Loại hình khác", "Nguyên liệu dùng trong ngày", "Nguyên liệu hạn 2 ngày", 130_000.0, 46_000.0, 0.75, 0.45),
}


SIZE_TIERS = {
    "Nhỏ": {"budget": 2_000_000.0, "cold_kg": 25.0},
    "Trung bình": {"budget": 3_500_000.0, "cold_kg": 45.0},
    "Lớn": {"budget": 5_500_000.0, "cold_kg": 75.0},
}


def get_genre_profile(genre: str) -> GenreProfile:
    return GENRE_PROFILES.get(genre, GENRE_PROFILES["Other"])


def assign_store_tiers_and_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Attach store size tier (Nhỏ / Trung bình / Lớn) and genre economic columns."""
    out = df.copy()
    store_avg = out.groupby("air_store_id")["visitors"].mean()
    q33, q67 = np.nanpercentile(store_avg.values, [33.3, 66.7]) if len(store_avg) >= 3 else (18.0, 35.0)

    def _tier(v: float) -> str:
        if v <= q33:
            return "Nhỏ"
        if v <= q67:
            return "Trung bình"
        return "Lớn"

    tier_map = {sid: _tier(float(val)) for sid, val in store_avg.items()}
    out["size_tier"] = out["air_store_id"].map(tier_map).fillna("Trung bình")
    out["budget_vnd"] = out["size_tier"].map(lambda t: SIZE_TIERS[t]["budget"])
    out["cold_kg"] = out["size_tier"].map(lambda t: SIZE_TIERS[t]["cold_kg"])

    out["unit_price"] = out["air_genre_name"].map(lambda g: get_genre_profile(g).price)
    out["unit_cost"] = out["air_genre_name"].map(lambda g: get_genre_profile(g).cost)
    out["attach_rate"] = out["air_genre_name"].map(lambda g: get_genre_profile(g).attach_rate)
    out["share_2d"] = out["air_genre_name"].map(lambda g: get_genre_profile(g).share_2d)
    return out
