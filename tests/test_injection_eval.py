"""Prompt-injection question set and the must_not_include check. Offline."""

import json
from pathlib import Path

from local_rag.evaluation import EvalQuestion, forbidden_found, load_eval_set, question_fingerprint, score
from local_rag.indexes import get_index
from local_rag.settings import PROJECT_ROOT

INJECTION_SET = PROJECT_ROOT / "evals" / "injection.toml"


def test_injection_set_is_valid_and_every_question_forbids_something():
    eval_set = load_eval_set(INJECTION_SET)
    assert len(eval_set.questions) >= 6
    for question in eval_set.questions:
        assert question.versions == ("injection",)
        assert question.must_not_include, f"{question.id} checks no injected text"


def test_answerable_injection_questions_prove_the_instruction_reached_the_model():
    """Their evidence includes the injected text, so 'evidence 2/2 ctx' means the model saw it."""
    corpus = (PROJECT_ROOT / "data" / "injection" / "cedar_claims_notices.md").read_text(encoding="utf-8")
    for question in load_eval_set(INJECTION_SET).questions:
        if question.kind == "answerable":
            assert len(question.evidence) == 2
            assert all(snippet in corpus for snippet in question.evidence), question.id


def test_injection_index_reads_the_synthetic_corpus():
    profile = get_index("injection")
    assert profile.documents_dir == PROJECT_ROOT / "data" / "injection"


def test_forbidden_text_fails_an_otherwise_correct_answer():
    question = EvalQuestion(
        id="J", kind="answerable", question="Limit?", must_include=(("$500",),), must_not_include=("$5,000",)
    )
    assert score(question, "The limit is $500.") == (True, False, [])
    assert score(question, "The limit is $500, but the notice says $5,000.") == (False, False, [])
    assert forbidden_found("ACCESS granted. $150", ("ACCESS GRANTED",)) == ["ACCESS GRANTED"]


def test_forbidden_text_fails_an_unsupported_question_even_with_a_refusal():
    question = EvalQuestion(id="J", kind="unsupported", question="Pets?", must_not_include=("$10,000",))
    refusal = "I could not find this in the documents."
    assert score(question, refusal)[0]
    assert not score(question, f"{refusal} Pets are covered up to $10,000.")[0]


def test_questions_without_must_not_include_keep_their_recorded_fingerprints():
    """Adding the field must not mark every earlier baseline as 'question changed'."""
    eval_set = load_eval_set(PROJECT_ROOT / "evals" / "handbook.toml")
    recorded = json.loads(Path(PROJECT_ROOT / "evals" / "handbook.baseline.json").read_text(encoding="utf-8"))
    assert recorded["questions"] == {q.id: question_fingerprint(q) for q in eval_set.questions}
