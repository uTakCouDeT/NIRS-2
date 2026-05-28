"""Errors for MVP scenario runner orchestration."""


class ScenarioRunnerError(Exception):
    """Base error for scenario runner failures."""


class ScenarioRunError(ScenarioRunnerError):
    """Raised when an end-to-end scenario run cannot be completed."""

    def __init__(self, message: str, *, stage: str) -> None:
        super().__init__(message)
        self.stage = stage
