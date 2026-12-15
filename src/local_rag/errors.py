class LocalRagError(Exception):
    """An expected, user-fixable problem such as a missing index or unreadable document."""


class AccessDeniedError(LocalRagError):
    """The caller's role does not allow what was asked (the API answers 403)."""
