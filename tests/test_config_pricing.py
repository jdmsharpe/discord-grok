"""Tests for the YAML-backed pricing loader."""

import importlib
import sys
import textwrap
from pathlib import Path


def _reload_pricing():
    for mod_name in ("discord_grok.config.pricing",):
        sys.modules.pop(mod_name, None)
    return importlib.import_module("discord_grok.config.pricing")


class TestPricingLoader:
    def test_bundled_yaml_loads_pricing_classes(self):
        pricing = _reload_pricing()
        assert pricing.MODEL_PRICING_CLASSES["flagship"] == (1.25, 0.20, 2.50)
        assert pricing.MODEL_PRICING_CLASSES["grok_4_6"] == (2.00, 0.50, 6.00)
        assert pricing.MODEL_PRICING_CLASSES["grok_4_5"] == (2.00, 0.30, 6.00)
        assert pricing.MODEL_PRICING_CLASSES["premium"] == (2.00, 0.20, 6.00)
        # `build` belongs to the retired grok-build-0.1; the class is kept for its history.
        assert pricing.MODEL_PRICING_CLASSES["build"] == (1.00, 0.20, 2.00)
        assert pricing.MODEL_PRICING_CLASSES["fast"] == (0.20, 0.05, 0.50)
        assert pricing.MODEL_PRICING_CLASSES["mini"] == (0.30, 0.075, 0.50)

    def test_bundled_yaml_loads_long_context_tiers(self):
        """Tiered classes double every rate once a prompt reaches 200k tokens."""
        pricing = _reload_pricing()
        assert pricing.LONG_CONTEXT_PRICING_CLASSES["flagship"] == (200_000, 2.50, 0.40, 5.00)
        assert pricing.LONG_CONTEXT_PRICING_CLASSES["grok_4_6"] == (200_000, 4.00, 1.00, 12.00)
        assert pricing.LONG_CONTEXT_PRICING_CLASSES["grok_4_5"] == (200_000, 4.00, 0.60, 12.00)
        assert pricing.LONG_CONTEXT_PRICING_CLASSES["build"] == (200_000, 2.00, 0.40, 4.00)
        # Classes without a long_context block bill flat at any prompt size.
        assert "premium" not in pricing.LONG_CONTEXT_PRICING_CLASSES
        assert "fast" not in pricing.LONG_CONTEXT_PRICING_CLASSES

    def test_bundled_yaml_loads_image_pricing(self):
        """Imagine image output is priced per resolution, not per model."""
        pricing = _reload_pricing()
        assert pricing.IMAGE_PRICING["grok-imagine-image-pro"] == {"1k": 0.05, "2k": 0.07}
        assert pricing.IMAGE_PRICING["grok-imagine-image-quality"] == {"1k": 0.05, "2k": 0.07}
        # grok-imagine-image is flat across resolutions but keeps the same shape.
        assert pricing.IMAGE_PRICING["grok-imagine-image"] == {"1k": 0.02, "2k": 0.02}

    def test_bundled_yaml_loads_input_image_surcharges(self):
        """docs.grok.com's `pricePerInputImage` (model table, 1e-10 USD ticks): $0.01 on
        Image 2.0 / Quality (and its Pro alias) and Video 1.5, $0.002 on the 1.0 ids."""
        pricing = _reload_pricing()
        assert pricing.IMAGE_INPUT_PRICING == {
            "grok-imagine-image-2.0": 0.01,
            "grok-imagine-image-quality": 0.01,
            "grok-imagine-image-pro": 0.01,
            "grok-imagine-image": 0.002,
        }
        assert pricing.VIDEO_INPUT_IMAGE_PRICING == {
            "grok-imagine-video": 0.002,
            "grok-imagine-video-1.5-preview": 0.01,
            "grok-imagine-video-1.5-lite": 0.01,
        }
        # Models without a declared surcharge use the highest published rate.
        assert pricing.UNKNOWN_IMAGE_INPUT_PRICING == 0.01
        assert pricing.UNKNOWN_VIDEO_INPUT_IMAGE_PRICING == 0.01

    def test_bundled_yaml_loads_video_pricing(self):
        """Imagine video output is priced per resolution, per second."""
        pricing = _reload_pricing()
        assert pricing.VIDEO_PRICING["grok-imagine-video"] == {"480p": 0.05, "720p": 0.07}
        assert pricing.VIDEO_PRICING["grok-imagine-video-1.5-preview"] == {
            "480p": 0.08,
            "720p": 0.14,
            "1080p": 0.25,
        }
        assert pricing.VIDEO_PRICING["grok-imagine-video-1.5-lite"] == {
            "480p": 0.02,
            "720p": 0.03,
            "1080p": 0.14,
        }
        assert pricing.UNKNOWN_VIDEO_MODEL_PRICING == 0.25

    def test_scalar_media_rate_normalizes_to_flat_resolution(self, monkeypatch, tmp_path: Path):
        """A scalar per_image/per_second — the pre-resolution shape — bills flat."""
        custom_yaml = tmp_path / "flat-pricing.yaml"
        custom_yaml.write_text(
            textwrap.dedent(
                """
                image_generation:
                  flat-img: { per_image: 0.11 }
                video_generation:
                  flat-vid: { per_second: 0.22 }
                """
            ).strip()
        )
        monkeypatch.setenv("XAI_PRICING_PATH", str(custom_yaml))

        pricing = _reload_pricing()

        assert pricing.IMAGE_PRICING == {"flat-img": {pricing.FLAT_RATE_RESOLUTION: 0.11}}
        assert pricing.VIDEO_PRICING == {"flat-vid": {pricing.FLAT_RATE_RESOLUTION: 0.22}}

    def test_removed_pricing_classes_are_absent(self):
        """code_fast and legacy_premium were dead config: stale rates no catalog
        model referenced. Re-adding one without a model to use it is a mistake."""
        pricing = _reload_pricing()
        assert "code_fast" not in pricing.MODEL_PRICING_CLASSES
        assert "legacy_premium" not in pricing.MODEL_PRICING_CLASSES

    def test_bundled_yaml_loads_flat_rates(self):
        pricing = _reload_pricing()
        assert pricing.TTS_PRICING_PER_MILLION_CHARS == 15.00

    def test_tool_invocation_pricing(self):
        pricing = _reload_pricing()
        assert pricing.TOOL_INVOCATION_PRICING["SERVER_SIDE_TOOL_WEB_SEARCH"] == 5.00
        assert pricing.TOOL_INVOCATION_PRICING["SERVER_SIDE_TOOL_ATTACHMENT_SEARCH"] == 5.00

    def test_unknown_image_fallback(self):
        pricing = _reload_pricing()
        assert pricing.UNKNOWN_IMAGE_MODEL_PRICING == 0.08

    def test_build_model_pricing_map_still_works(self):
        """End-to-end: command_options builds per-model pricing from catalog + classes."""
        # Force pricing reload to ensure command_options picks up bundled YAML.
        _reload_pricing()
        for mod in ("discord_grok.cogs.grok.command_options",):
            sys.modules.pop(mod, None)
        from discord_grok.cogs.grok.command_options import build_model_pricing_map

        pricing_map = build_model_pricing_map()
        # grok-4.3 is in the 'flagship' class.
        assert pricing_map["grok-4.3"] == (1.25, 0.20, 2.50)
        # Every grok-4.20 variant bills at flagship rates per docs.grok.com.
        assert pricing_map["grok-4.20"] == (1.25, 0.20, 2.50)
        assert pricing_map["grok-4.20-non-reasoning"] == (1.25, 0.20, 2.50)
        assert pricing_map["grok-4.20-multi-agent"] == (1.25, 0.20, 2.50)
        # grok-4.6 and grok-4.5 share $2.00/$6.00 but differ on cached reads, so
        # neither may collapse into the other or into `premium` ($0.20 cached).
        # grok-4.7 bills at grok-4.6's rates through the same class.
        assert pricing_map["grok-4.7"] == (2.00, 0.50, 6.00)
        assert pricing_map["grok-4.6"] == (2.00, 0.50, 6.00)
        assert pricing_map["grok-4.5"] == (2.00, 0.30, 6.00)
        assert pricing_map["grok-4.6"] != pricing_map["grok-4.5"]
        # grok-build-0.1 is retired and no longer in the menu; only its YAML class remains.
        assert "grok-build-0.1" not in pricing_map

    def test_build_model_long_context_map_joins_catalog(self):
        """End-to-end: every catalog chat model picks up its class's long tier."""
        _reload_pricing()
        for mod in ("discord_grok.cogs.grok.command_options",):
            sys.modules.pop(mod, None)
        from discord_grok.cogs.grok.command_options import build_model_long_context_map

        tier_map = build_model_long_context_map()
        # flagship: grok-4.3 and every grok-4.20 variant double past 200k prompt tokens.
        assert tier_map["grok-4.3"] == (200_000, 2.50, 0.40, 5.00)
        assert tier_map["grok-4.20"] == (200_000, 2.50, 0.40, 5.00)
        assert tier_map["grok-4.20-non-reasoning"] == (200_000, 2.50, 0.40, 5.00)
        assert tier_map["grok-4.20-multi-agent"] == (200_000, 2.50, 0.40, 5.00)
        assert tier_map["grok-4.7"] == (200_000, 4.00, 1.00, 12.00)
        assert tier_map["grok-4.6"] == (200_000, 4.00, 1.00, 12.00)
        assert tier_map["grok-4.5"] == (200_000, 4.00, 0.60, 12.00)
        assert "grok-build-0.1" not in tier_map

    def test_env_var_override_path(self, monkeypatch, tmp_path: Path):
        custom_yaml = tmp_path / "custom-pricing.yaml"
        custom_yaml.write_text(
            textwrap.dedent(
                """
                pricing_classes:
                  premium: { input_per_million: 10.0, cached_input_per_million: 1.0, output_per_million: 30.0 }
                image_generation:
                  custom-img: { per_image: 0.50 }
                video_generation:
                  per_second: 0.15
                text_to_speech:
                  per_million_chars: 9.0
                tools:
                  SERVER_SIDE_TOOL_FAKE: { per_1k_invocations: 1.0 }
                fallbacks:
                  unknown_image_model: { per_image: 0.99 }
                """
            ).strip()
        )
        monkeypatch.setenv("XAI_PRICING_PATH", str(custom_yaml))

        pricing = _reload_pricing()

        assert pricing.MODEL_PRICING_CLASSES == {"premium": (10.0, 1.0, 30.0)}
        # Overrides written before the long-context split simply have no tiers.
        assert pricing.LONG_CONTEXT_PRICING_CLASSES == {}
        # Scalar rows predate the per-resolution split and bill flat.
        assert pricing.IMAGE_PRICING == {"custom-img": {pricing.FLAT_RATE_RESOLUTION: 0.50}}
        # Legacy flat video shape: no per-model rows; the flat rate becomes
        # the unknown-model fallback.
        assert pricing.VIDEO_PRICING == {}
        assert pricing.UNKNOWN_VIDEO_MODEL_PRICING == 0.15
        assert pricing.TTS_PRICING_PER_MILLION_CHARS == 9.0
        assert pricing.UNKNOWN_IMAGE_MODEL_PRICING == 0.99
