from local_rag.cleaning import strip_headers_footers


def page(number: int, body: str, total: int = 6) -> str:
    return (
        f"Page {number} of {total}  Fileid: pub-15/2026 12:33 - 15-Dec-2025\n"
        "The type and rule above prints on all proofs. MUST be removed before printing.\n"
        f"{body}\n"
        f"Publication 15 (2026) {number}"
    )


def test_running_headers_footers_and_page_numbers_are_removed():
    # Body lines must not follow the page position or repeat, or they would look like headers too.
    pages = [page(n, f"Body text {n * n}.\nNote {'abcdef'[n - 1]}.") for n in range(1, 7)]
    cleaned = strip_headers_footers(pages)
    # The first occurrence of each repeated line is kept; later ones are removed.
    assert cleaned[0] == pages[0]
    for text in cleaned[1:]:
        assert "Fileid" not in text and "MUST be removed" not in text and "Publication 15" not in text
    assert cleaned[2] == "Body text 9.\nNote c."


def test_data_rows_that_differ_only_in_numbers_are_kept():
    pages = [
        f"Trial net estate tax ${n * 1234:,}.00\nWorked example {n * n}.\nTrial gift tax ${n * 77}" for n in range(1, 7)
    ]
    assert strip_headers_footers(pages) == pages


def test_bare_page_numbers_at_page_edges_are_removed():
    pages = ["ii\nContents\nChapter 1", "Intro text\n3", "More text\nPage 4"]
    assert strip_headers_footers(pages) == ["Contents\nChapter 1", "Intro text", "More text"]


def test_short_documents_keep_repeated_lines():
    pages = ["Title line\nA", "Title line\nB"]  # fewer than three pages: too little evidence
    assert strip_headers_footers(pages) == pages


def test_repeated_lines_in_the_middle_of_a_page_are_kept():
    middle = "Repeated note in the body."
    pages = [f"L1 {n}\nL2 {n}\nL3 {n}\nL4 {n}\n{middle}\nL6 {n}\nL7 {n}\nL8 {n}\nL9 {n}" for n in "abcdef"]
    assert all(middle in text for text in strip_headers_footers(pages))
