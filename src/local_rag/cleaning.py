"""Text cleaning applied while loading, before chunking.

Running headers and footers (titles, page numbers, printer slugs) repeat on most pages
of a PDF. Left in, they end up in many chunks, add the same noise to every embedding
from those pages, and can outrank real content for queries that share their words.
"""

import re

# Lines this close to the top or bottom of a page may be headers or footers. pypdf does
# not always keep the visual order, so a header can come out at the bottom and vice versa.
EDGE_LINES = 4
# A line counts as a running header/footer when it sits at a page edge on at least this
# share of the document's pages (and on at least MIN_PAGES pages).
REPEAT_SHARE = 0.5
MIN_PAGES = 3
# A bare page number ("12", "Page 12", "xii") as the first or last line of a page.
PAGE_NUMBER = re.compile(r"(?i)(page\s+)?(\d{1,4}|[ivxlcdm]{1,7})")
# Numbers short enough to be page numbers.
SHORT_NUMBER = re.compile(r"(?<![\d.,$])\d{1,4}(?![\d.,]\d)")


def _line_keys(line: str, page_index: int) -> set[str]:
    """Ways a line can repeat across pages.

    The exact text (spacing and case ignored), plus one variant per number that could be
    a page number, with that number written relative to the page's position: "Page 3 of 59"
    on the 3rd page and "Page 4 of 59" on the 4th give the same key. Numbers that do not
    follow the page position (amounts, years, section numbers) stay as they are, so data
    rows such as "Trial net estate tax $1,234" are not mistaken for running headers.
    """
    text = " ".join(line.split()).lower()
    keys = {text}
    for match in SHORT_NUMBER.finditer(text):
        offset = int(match.group()) - page_index
        keys.add(f"{text[: match.start()]}<page{offset:+d}>{text[match.end() :]}")
    return keys


def _edge_indexes(lines: list[str]) -> list[int]:
    content = [index for index, line in enumerate(lines) if line.strip()]
    return sorted(set(content[:EDGE_LINES] + content[-EDGE_LINES:]))


def repeated_edge_keys(pages: list[str]) -> set[str]:
    """Keys of lines that appear at a page edge on most pages of one document."""
    if len(pages) < MIN_PAGES:
        return set()
    counts: dict[str, int] = {}
    for page_index, page in enumerate(pages, start=1):
        lines = page.splitlines()
        keys = set().union(*(_line_keys(lines[index], page_index) for index in _edge_indexes(lines)))
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
    needed = max(MIN_PAGES, REPEAT_SHARE * len(pages))
    return {key for key, count in counts.items() if count >= needed}


def strip_headers_footers(pages: list[str]) -> list[str]:
    """Remove running headers/footers and bare page numbers from the pages of one document.

    The first occurrence of each repeated line is kept, so text that only looks like a
    header (a footnote printed on every page, say) is never lost entirely.
    """
    repeated = repeated_edge_keys(pages)
    seen: set[str] = set()
    cleaned = []
    for page_index, page in enumerate(pages, start=1):
        lines = page.splitlines()
        edges = _edge_indexes(lines)
        outermost = {edges[0], edges[-1]} if edges else set()
        drop = set()
        for index in edges:
            if index in outermost and PAGE_NUMBER.fullmatch(lines[index].strip()):
                drop.add(index)
                continue
            matches = _line_keys(lines[index], page_index) & repeated
            if matches:
                if matches & seen:
                    drop.add(index)
                seen |= matches
        cleaned.append("\n".join(line for index, line in enumerate(lines) if index not in drop).strip())
    return cleaned
