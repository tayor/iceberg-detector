"""
Quick Filter Presets for Detection Sensitivity - Iceberg Detector.

Provides predefined sensitivity profiles for iceberg detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class SensitivityLevel(str, Enum):
    """Predefined sensitivity levels."""
    CONSERVATIVE = "conservative"
    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"
    CUSTOM = "custom"


@dataclass
class FilterPreset:
    """A detection filter preset configuration."""
    name: str
    level: SensitivityLevel
    min_confidence: float
    min_volume_ratio: float
    min_order_count: int
    max_price_deviation_pct: float
    description: str
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "level": self.level.value,
            "min_confidence": self.min_confidence,
            "min_volume_ratio": self.min_volume_ratio,
            "min_order_count": self.min_order_count,
            "max_price_deviation_pct": self.max_price_deviation_pct,
            "description": self.description,
        }


# Predefined presets
PRESETS: dict[SensitivityLevel, FilterPreset] = {
    SensitivityLevel.CONSERVATIVE: FilterPreset(
        name="Conservative",
        level=SensitivityLevel.CONSERVATIVE,
        min_confidence=0.85,
        min_volume_ratio=3.0,
        min_order_count=5,
        max_price_deviation_pct=0.1,
        description="High confidence only. Fewer false positives but may miss some icebergs.",
    ),
    SensitivityLevel.BALANCED: FilterPreset(
        name="Balanced",
        level=SensitivityLevel.BALANCED,
        min_confidence=0.70,
        min_volume_ratio=2.0,
        min_order_count=3,
        max_price_deviation_pct=0.2,
        description="Recommended for most use cases. Good balance of precision and recall.",
    ),
    SensitivityLevel.AGGRESSIVE: FilterPreset(
        name="Aggressive",
        level=SensitivityLevel.AGGRESSIVE,
        min_confidence=0.50,
        min_volume_ratio=1.5,
        min_order_count=2,
        max_price_deviation_pct=0.3,
        description="Catches more potential icebergs but higher false positive rate.",
    ),
}


class FilterPresetManager:
    """
    Manages detection filter presets.
    
    Features:
    - Quick preset selection
    - Custom preset creation
    - Preset comparison
    """
    
    def __init__(self):
        self._presets = dict(PRESETS)
        self._active_preset = SensitivityLevel.BALANCED
        self._custom_preset: FilterPreset | None = None
    
    def get_preset(self, level: SensitivityLevel) -> FilterPreset:
        """Get a preset by level."""
        if level == SensitivityLevel.CUSTOM and self._custom_preset:
            return self._custom_preset
        return self._presets.get(level, self._presets[SensitivityLevel.BALANCED])
    
    def get_active(self) -> FilterPreset:
        """Get the currently active preset."""
        return self.get_preset(self._active_preset)
    
    def set_active(self, level: SensitivityLevel) -> None:
        """Set the active preset."""
        self._active_preset = level
    
    def create_custom(
        self,
        min_confidence: float,
        min_volume_ratio: float,
        min_order_count: int,
        max_price_deviation_pct: float,
    ) -> FilterPreset:
        """Create a custom preset."""
        self._custom_preset = FilterPreset(
            name="Custom",
            level=SensitivityLevel.CUSTOM,
            min_confidence=min_confidence,
            min_volume_ratio=min_volume_ratio,
            min_order_count=min_order_count,
            max_price_deviation_pct=max_price_deviation_pct,
            description="User-defined custom settings.",
        )
        self._active_preset = SensitivityLevel.CUSTOM
        return self._custom_preset
    
    def list_presets(self) -> list[FilterPreset]:
        """List all available presets."""
        presets = list(self._presets.values())
        if self._custom_preset:
            presets.append(self._custom_preset)
        return presets
    
    def compare_presets(self) -> list[dict[str, Any]]:
        """Get comparison data for all presets."""
        return [p.to_dict() for p in self.list_presets()]
