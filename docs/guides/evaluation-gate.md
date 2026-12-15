# The evaluation gate

Tests prove the code runs; the evaluation proves the answers are still right. A question set (`evals/handbook.toml`, or `RAG_EVAL_SET`) lists questions with the facts each answer must contain, and questions the documents cannot answer, which must be declined. Its **baseline** (`evals/handbook.baseline.json`, next to the set) records which runs passed, together with the models, settings, prompt fingerprints, and a fingerprint of each question.

## Run it

```powershell
.\start-ollama.ps1                                            # in another terminal
uv run python -m local_rag eval --version v2 v3 --baseline
```

The run prints every result and the summary, then compares with the baseline and exits with status 1 when:

- a run that passed in the baseline fails now (**regression**);
- the prompt, chat or embedding model, temperature, context size, or `RAG_RETRIEVE_K` changed (**not comparable**);
- a question was edited or removed (**not comparable**; a changed `note` does not count);
- nothing could be compared (for example an index the baseline does not cover).

It reports without failing: improvements (failed before, pass now), known failures that still fail, and runs not in the baseline (new questions or indexes). The gate runs by hand before merging, because it needs Ollama; its summary goes in the pull request. Running it in CI is planned (#1).

## When the gate fails on purpose

A new prompt, model, or better question is a deliberate change that the old baseline cannot judge. Then:

1. Read the answers that changed; compare the summary with the last recorded baseline (`git log -p evals/*.baseline.json` shows when and why it changed).
2. If the change is an improvement, record a new baseline from a full run: `eval --version v2 v3 --record-baseline` (no `--id` or `--k`).
3. Commit the baseline with the change, paste the run summary in the pull request, and explain the change in the pull request. CI flags edited eval files for the reviewer.

## Add questions

Add `[[questions]]` to the set (the format is described at the top of `evals/handbook.toml`), try them with `eval --id <new ids>`, then record a new baseline so they are protected. An offline test (`test_project_baseline_matches_the_question_set`) fails while the set and its baseline disagree, so a question cannot be changed without recording a new baseline.

## Rules

- Never make a failing change pass by editing or removing a question, loosening `must_include`, or re-recording the baseline to hide a regression.
- Temperature 0 keeps runs repeatable; timing still varies with machine load, so compare times only within one session.
- String matching is a quick regression signal, not a judgment of quality: read the answers when a result changes.
