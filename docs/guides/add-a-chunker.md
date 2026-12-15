# Add a chunker (a chunking strategy)

A chunker receives one loaded `Document` and returns its chunks. Each chunk keeps the document's metadata and adds `start_index`, the character offset of its text in the document; the kit numbers the chunks per source afterwards. To treat formats differently, use the document's `text_format` metadata (`markdown` or `plain`), never the file suffix.

## Steps

1. In a plugin module (client repository) or `src/local_rag/chunkers/<name>.py` (kit):

   ```python
   from langchain_core.documents import Document

   import local_rag


   def split_by_paragraph(document: Document) -> list[Document]:
       text, chunks, offset = document.page_content, [], 0
       for part in text.split("\n\n"):
           start = text.index(part, offset)
           offset = start + len(part)
           if part.strip():
               chunks.append(Document(page_content=part, metadata={**document.metadata, "start_index": start}))
       return chunks


   local_rag.register_chunker("paragraphs", split_by_paragraph)
   ```

   In the kit, register it in `chunkers/__init__.py` instead, next to `fixed`, `markdown_headings`, and `sections`.

2. Choose it per index: `chunking = "paragraphs"` in `config/indexes.toml`.
3. Look at the chunks before indexing: `uv run python -m local_rag inspect --chunking paragraphs`.
4. Re-index that index and run [the evaluation gate](evaluation-gate.md). A new strategy becomes a kit default only with an evaluation result that shows a benefit (record it in the pull request).

## What the contract checks (`check_chunker`)

It runs automatically on every registered strategy (`tests/contract/`, and the client template's tests): every document gets chunks; chunks keep the metadata; `start_index` points at the chunk's text; no text is lost; the same input gives the same chunks.
