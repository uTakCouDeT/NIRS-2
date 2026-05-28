"""Bundle-generation errors."""


class BundleGenerationError(Exception):
    """Base class for bundle-generation errors."""


class InvalidBundleGenerationConfigError(BundleGenerationError):
    """Raised when bundle-generation configuration is invalid."""
