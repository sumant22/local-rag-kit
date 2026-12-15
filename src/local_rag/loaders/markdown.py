"""Markdown (and plain UTF-8 text) loader."""


def markdown_to_text(data: bytes) -> str:
    # utf-8-sig drops a byte-order mark that some Windows editors add. Windows (CRLF) and
    # old Mac (CR) line endings become "\n": otherwise "\r" ends up in heading names and
    # chunk text, and the same document saved on another system would chunk differently.
    text = data.decode("utf-8-sig")
    return text.replace("\r\n", "\n").replace("\r", "\n")
