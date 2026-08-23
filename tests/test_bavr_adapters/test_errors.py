"""Tests for error hierarchy."""

from bavr_adapters.core.errors import (
    AdapterError, EncodingError, DecodingError, MappingError,
    ShapeError, DeviceError, FeedbackError, TransitionError,
)


class TestErrors:
    def test_hierarchy(self):
        assert issubclass(EncodingError, AdapterError)
        assert issubclass(DecodingError, AdapterError)
        assert issubclass(MappingError, AdapterError)
        assert issubclass(ShapeError, AdapterError)
        assert issubclass(DeviceError, AdapterError)

    def test_raise_and_catch(self):
        try:
            raise EncodingError("test")
        except AdapterError:
            pass  # Should be caught
