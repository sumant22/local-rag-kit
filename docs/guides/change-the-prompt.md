# Change the prompt

Prompt wording is data, not code: a prompt set is a folder with `system.md`, `user.md`, and `prompt.toml`. The kit's set is [src/local_rag/prompts/default](../../src/local_rag/prompts/default).

## Steps

1. Copy the `default` folder to `prompts/<name>/` in your repository and edit it. `user.md` must keep `{question}` and `{context}`; `system.md` may use `{abstain_message}`. Keep `abstain_message` and `abstain_marker` in `prompt.toml` consistent: the evaluation uses the marker to recognize refusals.
2. Set `RAG_PROMPTS_DIR=prompts` in `.env`, and `prompt = "<name>"` on the indexes that should use it (`config/indexes.toml`).
3. Check it: `config show` lists the prompt sets with their fingerprints.
4. Run the gate: `eval --baseline` **fails on purpose** with "prompt for <index> changed", because the baseline was measured with other wording. Read the answers and compare the summary with the last recorded run; if the new wording is better, record a new baseline (`--record-baseline`), and put the comparison and the reason in the pull request.

## Checked by

Validation when the set is loaded (missing files or placeholders are clear errors); a golden test of the default prompt (`tests/test_prompts.py`); the prompt fingerprint in every eval result and baseline.

Changing the kit's `default` set changes every index that uses it: do it only with an evaluation result that shows a benefit.
