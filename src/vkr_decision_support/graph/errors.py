"""Graph construction and lookup errors."""


class GraphError(Exception):
    """Base class for graph-layer errors."""


class GraphBuildError(GraphError):
    """Raised when an in-memory incident graph cannot be built."""


class DuplicateNodeIdError(GraphBuildError):
    """Raised when a graph contains duplicate node identifiers."""


class DuplicateEdgeIdError(GraphBuildError):
    """Raised when a graph contains duplicate edge identifiers."""


class DanglingEdgeReferenceError(GraphBuildError):
    """Raised when an edge references a missing source or target node."""


class GraphLookupError(GraphError):
    """Raised when a graph query references an unknown object."""


class UnknownNodeError(GraphLookupError):
    """Raised when a graph query references an unknown node."""


class UnknownEdgeError(GraphLookupError):
    """Raised when a graph query references an unknown edge."""
