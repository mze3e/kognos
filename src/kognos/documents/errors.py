"""Document conversion errors."""


class DocumentError(ValueError):
    """No passages should be used from the failed conversion."""


class ConfigError(DocumentError):
    """The optional conversion backend is unavailable."""
