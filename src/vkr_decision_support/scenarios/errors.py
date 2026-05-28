"""Project-specific scenario loading errors."""


class ScenarioLoadError(Exception):
    """Raised when a scenario file cannot be read or parsed."""


class UnsupportedScenarioFormatError(ScenarioLoadError):
    """Raised when a scenario file extension is not supported."""


class ScenarioValidationError(Exception):
    """Raised when scenario schema or structural validation fails."""
