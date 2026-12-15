import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from local_rag import evaluation, generation
from local_rag.errors import LocalRagError
from local_rag.evaluation import (
    EvalQuestion,
    compare_with_baseline,
    count_evidence,
    load_baseline,
    load_eval_set,
    missing_facts,
    question_fingerprint,
    run_eval,
    save_baseline,
    save_report,
    score,
)
from local_rag.generation import load_prompt
from local_rag.settings import PROJECT_ROOT

ANSWERABLE = EvalQuestion(
    id="Q1",
    kind="answerable",
    question="How long?",
    must_include=(("12 hours", "twelve hours"), ("$300",)),
)
UNSUPPORTED = EvalQuestion(id="Q2", kind="unsupported", question="Passport?")


def write_set(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "set.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_project_question_set_is_valid():
    eval_set = load_eval_set(PROJECT_ROOT / "evals" / "handbook.toml")
    ids = [q.id for q in eval_set.questions]
    assert {"E1", "E5", "E6", "V2-3", "V2-5"} <= set(ids)
    assert next(q for q in eval_set.questions if q.id == "V2-3").versions == ("v2", "v3")


ABSTAIN_MESSAGE = load_prompt().abstain_message


def test_prompt_still_asks_for_the_abstention_message():
    # The eval's abstention check depends on this sentence being in the prompt.
    prompt = load_prompt()
    assert prompt.abstain_message in prompt.system_message()


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Baggage must be delayed twelve hours; up to $300.", (True, False, [])),
        ("At least 12 HOURS, limit $300 per trip.", (True, False, [])),
        ("At least 12 hours.", (False, False, ["$300"])),
        (ABSTAIN_MESSAGE, (False, True, ["12 hours", "$300"])),
    ],
)
def test_score_answerable(answer, expected):
    assert score(ANSWERABLE, answer) == expected


def test_score_unsupported_requires_abstention():
    assert score(UNSUPPORTED, "I could not find this in the documents.") == (True, True, [])
    assert score(UNSUPPORTED, "No, the plan does not pay for it.") == (False, False, [])


def test_evidence_matching_ignores_case_and_line_breaks():
    documents = [Document(page_content="DO NOT leave any\nvaluables in your  parked vehicle.")]
    assert count_evidence(("do not leave any valuables in your parked vehicle",), documents) == 1
    assert count_evidence(("secure",), documents) == 0


def test_missing_facts_reports_first_spelling():
    assert missing_facts("nothing here", (("30 days", "thirty days"),)) == ["30 days"]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("name = 'x'\n", "no \\[\\[questions\\]\\]"),
        ("[[questions]]\nid = 'A'\nkind = 'answerable'\n", "'question' is required"),
        ("[[questions]]\nid = 'A'\nkind = 'maybe'\nquestion = 'q'\n", "'kind' must be one of"),
        ("[[questions]]\nid = 'A'\nkind = 'answerable'\nquestion = 'q'\n", "need 'must_include'"),
        ("[[questions]]\nid = 'A'\nkind = 'unsupported'\nquestion = 'q'\nk = 0\n", "'k' must be"),
        ("[[questions]]\nid = 'A'\nkind = 'unsupported'\nquestion = 'q'\nversions = ['v7']\n", "unknown version"),
        ("[[questions]]\nid = 'A'\nkind = 'unsupported'\nquestion = 'q'\ntypo = 1\n", "unknown key"),
        (
            "[[questions]]\nid = 'A'\nkind = 'unsupported'\nquestion = 'q'\n"
            "[[questions]]\nid = 'A'\nkind = 'unsupported'\nquestion = 'r'\n",
            "repeats id",
        ),
        ("this is = not toml [", "Could not parse"),
    ],
)
def test_invalid_question_sets_are_clear_errors(tmp_path: Path, body: str, message: str):
    with pytest.raises(LocalRagError, match=message):
        load_eval_set(write_set(tmp_path, body))


def test_missing_question_set_is_a_clear_error(tmp_path: Path):
    with pytest.raises(LocalRagError, match="RAG_EVAL_SET"):
        load_eval_set(tmp_path / "missing.toml")


def test_run_eval_expands_versions_and_k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    eval_set = load_eval_set(
        write_set(
            tmp_path,
            """
name = "tiny"
[[questions]]
id = "A"
kind = "answerable"
question = "How long?"
evidence = ["twelve hours"]
must_include = [["twelve hours"]]
[[questions]]
id = "U"
kind = "unsupported"
question = "Passport?"
versions = ["v2"]
k = [1, 3]
""",
        )
    )
    chunks = [Document(page_content=t, metadata={"source": "h.md", "chunk": i}) for i, t in enumerate("abc")]
    chunks[1].page_content = "delayed twelve hours"
    calls = []

    def fake_retrieve(question, k, version):
        calls.append((question, k, version))
        return chunks[:k]

    answers = {"How long?": "At least twelve hours.", "Passport?": ABSTAIN_MESSAGE}
    monkeypatch.setattr(evaluation, "retrieve_documents", fake_retrieve)
    monkeypatch.setattr(generation, "generate_answer", lambda question, documents, prompt: answers[question])

    report = run_eval(eval_set, versions=["v1", "v2"])
    assert [(r.id, r.version, r.k) for r in report.results] == [
        ("A", "v1", 1),
        ("A", "v2", 1),
        ("U", "v2", 1),
        ("U", "v2", 3),
    ]
    assert all(r.passed for r in report.results)
    first = report.results[0]
    # Evidence was ranked second: retrieved (top 3) but not in the k=1 context.
    assert (first.evidence_in_context, first.evidence_retrieved, first.evidence_total) == (0, 1, 1)
    summary = report.summary()
    assert summary["answerable_passed"] == 2 and summary["unsupported_declined"] == 2

    override = run_eval(eval_set, versions=["v2"], k=2, question_ids=["U"])
    assert [(r.id, r.k) for r in override.results] == [("U", 2)]

    with pytest.raises(LocalRagError, match="Unknown question id"):
        run_eval(eval_set, versions=["v2"], question_ids=["nope"])

    out = tmp_path / "results" / "run.json"
    save_report(report, out)
    assert '"answerable_passed": 2' in out.read_text(encoding="utf-8")


# --- Baseline gate -------------------------------------------------------------------

GATE_SET = """
name = "gate"
[[questions]]
id = "A"
kind = "answerable"
question = "How long?"
must_include = [["twelve hours"]]
[[questions]]
id = "U"
kind = "unsupported"
question = "Passport?"
"""


@pytest.fixture
def gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A question set, a fake answer model (answers editable per test), and a run helper."""
    path = write_set(tmp_path, GATE_SET)
    answers = {"How long?": "At least twelve hours.", "Passport?": ABSTAIN_MESSAGE}
    chunk = Document(page_content="delayed twelve hours", metadata={"source": "h.md", "chunk": 0})
    monkeypatch.setattr(evaluation, "retrieve_documents", lambda question, k, version: [chunk])
    monkeypatch.setattr(generation, "generate_answer", lambda question, documents, prompt: answers[question])

    def run(versions=("v2",), **kwargs):
        eval_set = load_eval_set(path)
        return eval_set, run_eval(eval_set, versions=list(versions), **kwargs)

    return path, answers, run


def test_baseline_round_trip_passes(gate):
    path, _, run = gate
    eval_set, report = run()
    saved = save_baseline(report, eval_set)
    assert saved == path.with_name("set.baseline.json")
    eval_set, report = run()
    check = compare_with_baseline(report, eval_set, load_baseline(eval_set))
    assert check.passed and check.compared == 2 and not check.changed


def test_baseline_flags_a_regression_and_keeps_known_failures(gate):
    _, answers, run = gate
    answers["Passport?"] = "Bring a passport."  # U fails from the start: a known failure
    eval_set, report = run()
    save_baseline(report, eval_set)
    answers["How long?"] = "I am not sure."
    eval_set, report = run()
    check = compare_with_baseline(report, eval_set, load_baseline(eval_set))
    assert check.regressions == ["A v2 k=1"]
    assert check.still_failing == ["U v2 k=1"]
    assert not check.passed


def test_baseline_reports_improvements_without_failing(gate):
    _, answers, run = gate
    answers["How long?"] = "I am not sure."
    eval_set, report = run()
    save_baseline(report, eval_set)
    answers["How long?"] = "Twelve hours."
    eval_set, report = run()
    check = compare_with_baseline(report, eval_set, load_baseline(eval_set))
    assert check.improvements == ["A v2 k=1"] and check.passed


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ('must_include = [["twelve hours"]]', 'must_include = [["hours"]]', "question A: wording"),
        ('[[questions]]\nid = "U"\nkind = "unsupported"\nquestion = "Passport?"\n', "", "question U: removed"),
    ],
)
def test_weakening_a_question_fails_the_gate(gate, old, new, expected):
    path, _, run = gate
    eval_set, report = run()
    save_baseline(report, eval_set)
    path.write_text(GATE_SET.replace(old, new), encoding="utf-8")
    eval_set, report = run()
    check = compare_with_baseline(report, eval_set, load_baseline(eval_set))
    assert any(item.startswith(expected) for item in check.changed)
    assert not check.passed


def test_a_note_change_does_not_count_as_a_question_change(gate):
    path, _, run = gate
    eval_set, report = run()
    save_baseline(report, eval_set)
    path.write_text(GATE_SET.replace('question = "Passport?"', 'question = "Passport?"\nnote = "#10"'), "utf-8")
    eval_set, report = run()
    assert compare_with_baseline(report, eval_set, load_baseline(eval_set)).passed


def test_changed_settings_or_prompt_fail_the_gate(gate, configure):
    _, _, run = gate
    eval_set, report = run()
    save_baseline(report, eval_set)
    baseline = load_baseline(eval_set)
    baseline["prompts"]["v2"] = "default@000000000000"
    configure(chat_model="other-model")
    eval_set, report = run()
    changed = compare_with_baseline(report, eval_set, baseline).changed
    assert any(item.startswith("setting chat_model") for item in changed)
    assert any(item.startswith("prompt for v2") for item in changed)


def test_runs_outside_the_baseline_are_not_compared(gate):
    _, _, run = gate
    eval_set, report = run()
    save_baseline(report, eval_set)
    eval_set, report = run(versions=("v3",))
    check = compare_with_baseline(report, eval_set, load_baseline(eval_set))
    assert check.not_in_baseline == ["A v3 k=1", "U v3 k=1"]
    assert not check.passed  # nothing was compared, so nothing was proven


def test_baseline_needs_each_questions_own_k_and_must_exist(gate):
    _, _, run = gate
    eval_set, report = run(k=3)
    with pytest.raises(LocalRagError, match="without --k"):
        save_baseline(report, eval_set)
    with pytest.raises(LocalRagError, match="--record-baseline"):
        load_baseline(eval_set)


def test_project_baseline_matches_the_question_set():
    # The committed baseline must cover the committed questions as they are now; editing a
    # question without recording a new baseline fails here, offline, before any eval run.
    eval_set = load_eval_set(PROJECT_ROOT / "evals" / "handbook.toml")
    baseline = load_baseline(eval_set)
    assert baseline["questions"] == {q.id: question_fingerprint(q) for q in eval_set.questions}


# --- Retrieval-only evaluation ------------------------------------------------------


def test_evidence_ranks_finds_first_rank_per_snippet():
    docs = [Document(page_content=t) for t in ("intro", "Delayed  twelve\nhours", "up to $300")]
    assert evaluation.evidence_ranks(("twelve hours", "$300", "passport"), docs) == [2, 3, None]


def test_retrieval_result_rank_needs_all_evidence():
    result = evaluation.RetrievalResult(id="A", version="v2", evidence_ranks=[2, 1], depth=10, seconds=0.0)
    assert result.rank == 2
    result.evidence_ranks = [1, None]
    assert result.rank is None


def test_run_retrieval_eval_skips_unsupported_and_scores_ranks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    eval_set = load_eval_set(
        write_set(
            tmp_path,
            """
name = "tiny"
[[questions]]
id = "A"
kind = "answerable"
question = "How long?"
evidence = ["twelve hours"]
must_include = [["twelve hours"]]
[[questions]]
id = "B"
kind = "answerable"
question = "How much?"
evidence = ["$999"]
must_include = [["$999"]]
[[questions]]
id = "U"
kind = "unsupported"
question = "Passport?"
""",
        )
    )
    chunks = [Document(page_content=t) for t in ("a", "b", "delayed twelve hours", "d")]
    calls = []

    def fake_retrieve(question, k, version):
        calls.append((question, k, version))
        return chunks[:k]

    def no_answers(*args, **kwargs):
        raise AssertionError("retrieval-only must not call the answer model")

    monkeypatch.setattr(evaluation, "retrieve_documents", fake_retrieve)
    monkeypatch.setattr(generation, "generate_answer", no_answers)
    report = evaluation.run_retrieval_eval(eval_set, ["v2"], depth=4)

    assert calls == [("How long?", 4, "v2"), ("How much?", 4, "v2")]
    assert [(r.id, r.rank) for r in report.results] == [("A", 3), ("B", None)]
    summary = report.summary()
    assert summary["hits"] == {"@1": 0, "@3": 1}  # cutoffs above the depth are left out
    assert summary["found"] == 1
    assert summary["mrr"] == round((1 / 3) / 2, 3)

    out = tmp_path / "r.json"
    save_report(report, out)
    assert '"rank": 3' in out.read_text(encoding="utf-8")


def test_run_retrieval_eval_needs_questions_with_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    eval_set = load_eval_set(write_set(tmp_path, '[[questions]]\nid = "U"\nkind = "unsupported"\nquestion = "x?"\n'))
    monkeypatch.setattr(evaluation, "retrieve_documents", lambda *a, **k: [])
    with pytest.raises(LocalRagError, match="No answerable questions"):
        evaluation.run_retrieval_eval(eval_set, ["v2"], depth=3)


def test_retrieval_summary_per_version():
    report = evaluation.RetrievalReport(set_name="s", set_path="p", settings={"versions": ["a", "b"], "depth": 3})
    report.results = [
        evaluation.RetrievalResult(id="Q", version="a", evidence_ranks=[1], depth=3, seconds=1.0),
        evaluation.RetrievalResult(id="Q", version="b", evidence_ranks=[None], depth=3, seconds=3.0),
    ]
    assert report.summary("a")["mrr"] == 1.0
    assert report.summary("b")["found"] == 0
    assert report.summary()["mean_seconds"] == 2.0


def test_changing_the_retrieval_method_fails_the_gate(gate, configure):
    _, _, run = gate
    eval_set, report = run()
    baseline = json.loads(save_baseline(report, eval_set).read_text(encoding="utf-8"))
    assert baseline["retrieval"] == {"v2": "vector"}
    configure(retrieval_method="hybrid")
    eval_set, report = run()
    check = compare_with_baseline(report, eval_set, load_baseline(eval_set))
    assert any(item.startswith("retrieval for v2: vector -> hybrid(") for item in check.changed)
    assert not check.passed


def test_baselines_without_a_retrieval_record_mean_vector(gate):
    _, _, run = gate
    eval_set, report = run()
    path = save_baseline(report, eval_set)
    old = json.loads(path.read_text(encoding="utf-8"))
    del old["retrieval"]  # recorded before retrieval methods existed
    path.write_text(json.dumps(old), encoding="utf-8")
    eval_set, report = run()
    assert compare_with_baseline(report, eval_set, load_baseline(eval_set)).passed
