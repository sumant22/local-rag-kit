class LocalRagError(Exception):
    """An expected, user-fixable problem such as a missing index or unreadable document."""


class AccessDeniedError(LocalRagError):
    """The caller's role does not allow what was asked (the API answers 403)."""


class ModelTimeoutError(LocalRagError):
    """The model server did not answer within RAG_MODEL_TIMEOUT (the API answers 504)."""


class InputLimitError(LocalRagError):
    """A question or request is larger than a configured limit (the API answers 422)."""
