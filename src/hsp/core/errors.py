"""Domain-specific exception hierarchy for the hsp pipeline."""


class HspError(Exception):
    """Base error for all hsp pipeline failures."""


class ConfigError(HspError):
    """Raised when configuration files or invariants are invalid."""


class SchemaValidationError(HspError):
    """Raised when incoming records violate Pydantic or Pandera schemas."""


class LeakageError(HspError):
    """Raised when naive timestamps or lookahead timing violations occur."""


class CostGuardError(HspError):
    """Raised when an API call would exceed configured USD or request budgets."""


class IngestionError(HspError):
    """Raised when an upstream data provider fails after retries."""
