"""Tests for filter preset utilities."""

from iceberg_detector.utils.filter_presets import (
    FilterPreset,
    FilterPresetManager,
    SensitivityLevel,
)


def test_preset_to_dict():
    """Preset serialization should include core fields."""
    preset = FilterPreset(
        name="Test",
        level=SensitivityLevel.AGGRESSIVE,
        min_confidence=0.6,
        min_volume_ratio=2.0,
        min_order_count=3,
        max_price_deviation_pct=0.2,
        description="Test preset",
    )

    payload = preset.to_dict()

    assert payload["level"] == "aggressive"
    assert payload["min_order_count"] == 3
    assert payload["description"] == "Test preset"


def test_default_active_preset():
    """Manager should default to balanced preset."""
    manager = FilterPresetManager()

    active = manager.get_active()

    assert active.level == SensitivityLevel.BALANCED
    assert active.min_confidence == 0.70


def test_custom_preset_creation():
    """Custom presets should be created and activated."""
    manager = FilterPresetManager()

    custom = manager.create_custom(
        min_confidence=0.9,
        min_volume_ratio=4.0,
        min_order_count=6,
        max_price_deviation_pct=0.05,
    )

    assert custom.level == SensitivityLevel.CUSTOM
    assert manager.get_active().level == SensitivityLevel.CUSTOM

    presets = manager.list_presets()
    assert any(p.level == SensitivityLevel.CUSTOM for p in presets)


def test_compare_presets_includes_custom():
    """Preset comparison should include custom entries when available."""
    manager = FilterPresetManager()
    manager.create_custom(0.6, 2.5, 4, 0.15)

    comparison = manager.compare_presets()

    levels = {item["level"] for item in comparison}
    assert "custom" in levels
