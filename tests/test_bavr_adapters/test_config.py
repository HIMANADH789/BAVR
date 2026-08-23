"""Tests for configuration."""

from bavr_adapters.config.schema import AdapterConfig, EncodingConfig, DecodingConfig


class TestAdapterConfig:
    def test_defaults(self):
        config = AdapterConfig()
        assert config.encoding.default_step == 0
        assert config.decoding.clone is False

    def test_serialization(self):
        config = AdapterConfig(encoding=EncodingConfig(default_step=5, validate_nan=True))
        d = config.to_dict()
        assert d["encoding"]["default_step"] == 5

        config2 = AdapterConfig.from_dict(d)
        assert config2.encoding.default_step == 5
        assert config2.encoding.validate_nan is True

    def test_json_round_trip(self):
        config = AdapterConfig()
        json_str = config.to_json()
        config2 = AdapterConfig.from_json(json_str)
        assert config2.encoding.default_step == config.encoding.default_step
