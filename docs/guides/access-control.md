# Control who can see which documents

Access control level 1: API keys map to roles, and each role can retrieve only chunks whose metadata matches its filters. It applies to the HTTP API (`serve`, Docker). The CLI is for administrators and is not restricted.

## How it works

1. Documents carry metadata: built-in `source` (file path), `page`, `section`, plus anything you set in `_metadata.toml` (for example `department`). See README, "Document metadata and filters".
2. `config/access.toml` (setting `RAG_ACCESS_FILE`) defines roles as metadata filters.
3. `RAG_API_KEYS` maps keys to roles. Every call to `/indexes`, `/ask`, or `/feedback` sends its key in the `X-API-Key` header.
4. On `/ask` the role's filters are added to the search, so chunks outside the role are never retrieved and never reach the answer model. The caller's own filters can narrow the search but not widen it; asking for values outside the role returns 403.

**Default deny:** a chunk without the role's metadata key matches nothing, so unlabelled documents are hidden from every filtered role. A role must either list filters or say `all_documents = true`; a role with neither is refused at start-up.

## Steps

1. Label the documents in `_metadata.toml` and re-index:

   ```toml
   [files."hr/leave-policy.pdf"]
   department = "hr"

   [files."company/office-hours.md"]
   department = "all"
   ```

2. Define the roles in your access file (copy `config/access.toml` into the client repository and set `RAG_ACCESS_FILE`):

   ```toml
   [roles.hr]
   description = "HR staff: HR and company-wide documents"
   filters = { department = ["hr", "all"] }

   [roles.admin]
   all_documents = true
   ```

   Several keys in `filters` must all match (`{ department = ["hr"], year = [2026] }`).

3. Generate one key per user or application, at least 20 characters:

   ```powershell
   uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

4. Put the keys in `.env` or the server's environment (Docker: `deploy/.env`), never in a committed file:

   ```
   RAG_API_KEYS=hr:<key-1>,admin:<key-2>
   ```

5. Restart the server. Roles and keys are read at start-up; a wrong role name, a short key, or a broken access file stops the start with a message that never shows the key.

6. Check: call `/ask` with each key and confirm the cited sources (the tests in `tests/test_access.py` show the pattern).

## Notes

- Without `RAG_API_KEYS` the API is open: every caller sees every document, and the server prints a warning. Keep it on `127.0.0.1` then.
- Keys travel in a header: put HTTPS in front (a reverse proxy) before opening the API to a network.
- `/` (demo page) and `/health` stay open; the demo page has an API key field (kept for the browser tab only).
- The query log records the role, never the key.
- Removing a user = removing their key and restarting. Level 2 (company sign-in, groups to roles) and level 3 (per-document permissions synced from SharePoint or Drive) build on the same filters after v1.0.
