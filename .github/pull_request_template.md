## Summary
<!-- What changed and why. One build-order step or one focused fix per PR. -->

## Checks
<!-- Commands run and their results (inspect/index/ask/eval output, notebook cells, etc.). -->

## Guard rails
- [ ] `uv run python -m local_rag eval --version v2 v3 --baseline` passed (paste the summary above), or not needed because answers cannot change (docs, CI, tests only)
- [ ] Existing tests, eval questions, or baselines changed: no / yes, because: <!-- why; CI flags these files -->

## Docs updated
- [ ] `CHANGELOG.md` — entry under "Unreleased" for user-visible changes
- [ ] `README.md` / `docs/` — updated if commands, setup, or behavior changed
- [ ] Evaluation re-run if prompt, model, chunking, or retrieval changed

## Next
<!-- The single next step after this merges. -->
