"""
Lightweight Bilingual (Vietnamese / English) NLP Intent Extractor.

Translates free-text operational queries (e.g., "Cuối tuần mưa lớn ở quán Izakaya,
đặt bàn trước tăng mạnh") into structured restaurant scenario parameters for
real-time forecasting and stochastic decision support.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict


GENRE_KEYWORDS = {
    "Izakaya": ["izakaya", "nhậu", "bia", "quán nhậu"],
    "Cafe": ["cafe", "cà phê", "coffee", "trà", "bánh"],
    "Italian/French": ["italian", "french", "ý", "pháp", "pasta", "pizza", "steak"],
    "Dining bar": ["dining bar", "bar", "bistro", "wine", "rượu vang"],
    "Japanese food": ["japanese", "nhật", "sushi", "ramen", "udon", "sashimi"],
    "Bar/Cocktail": ["cocktail", "pub", "lounge"],
    "Yakiniku/Korean food": ["yakiniku", "korean", "hàn", "nướng", "bbq", "lẩu"],
    "Okonomiyaki/Monja/Teppanyaki": ["okonomiyaki", "teppanyaki", "monja"],
    "Creative cuisine": ["creative", "fusion", "sáng tạo"],
}


@dataclass
class ParsedScenario:
    genre: str
    is_weekend: int
    holiday_flg: int
    is_holiday_eve: int
    rain_mm: float
    res_adv_multiplier: float
    res_morning_multiplier: float
    risk_mode: str  # "balanced" | "conservative" | "aggressive"
    summary: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def parse_operational_query(query: str) -> ParsedScenario:
    """Extract structured operational parameters from a free-text query."""
    text = (query or "").strip().lower()

    # 1. Detect genre
    genre = "Izakaya"
    for g_name, kws in GENRE_KEYWORDS.items():
        if any(kw in text for kw in kws):
            genre = g_name
            break

    # 2. Detect calendar regime
    is_holiday = int(
        any(k in text for k in ["ngày lễ", "lễ", "golden week", "holiday", "tết", "nghỉ lễ"])
    )
    is_holiday_eve = int(
        any(k in text for k in ["đêm trước lễ", "trước lễ", "holiday eve", "eve"])
    )
    is_weekend = int(
        any(k in text for k in ["cuối tuần", "thứ sáu", "thứ bảy", "chủ nhật", "weekend", "fri", "sat"])
    )
    if is_holiday or is_holiday_eve:
        # Holidays often behave like peak days even if mid-week
        pass

    # 3. Detect weather / rain
    rain_mm = 0.0
    mm_match = re.search(r"(\d+(?:\.\d+)?)\s*mm", text)
    if mm_match:
        rain_mm = float(mm_match.group(1))
    elif any(k in text for k in ["mưa lớn", "mưa to", "bão", "heavy rain", "storm"]):
        rain_mm = 15.0
    elif any(k in text for k in ["mưa nhỏ", "mưa phùn", "mưa", "rain", "rainy"]):
        rain_mm = 5.0

    # 4. Detect reservation surge / drop
    res_adv_mult = 1.0
    if any(k in text for k in ["đặt bàn tăng mạnh", "đặt bàn cao", "full bàn", "surge", "high booking", "đông đặt trước"]):
        res_adv_mult = 1.8
    elif any(k in text for k in ["đặt bàn tăng", "nhiều đặt bàn", "more booking"]):
        res_adv_mult = 1.4
    elif any(k in text for k in ["ít đặt bàn", "không đặt bàn", "vãng lai", "walk-in", "low booking"]):
        res_adv_mult = 0.3

    res_morn_mult = 1.0
    if any(k in text for k in ["buổi sáng tăng", "gọi sáng", "morning surge", "đặt sáng nhiều"]):
        res_morn_mult = 1.8
    elif any(k in text for k in ["ít khách sáng", "no morning"]):
        res_morn_mult = 0.4

    # 5. Detect risk preference
    risk_mode = "balanced"
    if any(k in text for k in ["an toàn", "tránh thiếu", "cẩn trọng", "conservative", "low risk", "cvar"]):
        risk_mode = "conservative"
    elif any(k in text for k in ["tiết kiệm", "tối ưu chi phí", "aggressive", "cost"]):
        risk_mode = "aggressive"

    tags = [f"Loại hình: {genre}"]
    if is_holiday:
        tags.append("Ngày lễ")
    elif is_holiday_eve:
        tags.append("Đêm trước lễ")
    elif is_weekend:
        tags.append("Cuối tuần")
    else:
        tags.append("Ngày thường")

    tags.append(f"Mưa: {rain_mm:.1f} mm")
    tags.append(f"Đặt bàn trước: x{res_adv_mult:.1f}")
    tags.append(f"Rủi ro: {risk_mode}")

    return ParsedScenario(
        genre=genre,
        is_weekend=is_weekend,
        holiday_flg=is_holiday,
        is_holiday_eve=is_holiday_eve,
        rain_mm=rain_mm,
        res_adv_multiplier=res_adv_mult,
        res_morning_multiplier=res_morn_mult,
        risk_mode=risk_mode,
        summary=" | ".join(tags),
    )
