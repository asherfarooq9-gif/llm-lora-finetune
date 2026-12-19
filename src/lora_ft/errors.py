"""Exception types. One base class so the CLI can fail with a clean message."""


class LoraFtError(Exception):
    """Base error for user-facing failures (bad config, bad data, bad template)."""


class ConfigError(LoraFtError):
    """Configuration is missing, malformed or unsafe."""


class DataError(LoraFtError):
    """Input data is malformed or violates a pipeline invariant."""


class TemplateError(LoraFtError):
    """The tokenizer's chat template cannot be used for training."""
