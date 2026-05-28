"""Action catalog access-layer errors."""


class ActionCatalogError(Exception):
    """Base class for action catalog errors."""


class ActionCatalogBuildError(ActionCatalogError):
    """Raised when an action catalog cannot be built."""


class DuplicateActionIdError(ActionCatalogBuildError):
    """Raised when multiple actions share the same identifier."""


class MissingActionIdError(ActionCatalogBuildError):
    """Raised when an action definition has no usable identifier."""


class UnknownActionError(ActionCatalogError):
    """Raised when an action lookup references an unknown action."""
