"""Run a saved question set against an index and score the results.

Question sets are TOML files (see `evals/handbook.toml` for the format), so each client
or corpus keeps its own set next to its configuration. Scoring is deliberately simple
string matching: it catches regressions quickly and repeatably, but it does not replace
reading the answers when a result changes.
"""

import hashlib
import json
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from .errors import LocalRagError
from .generation import Prompt, guarded_answer, is_abstention, load_prompt, source_names
from .indexes import get_index, index_names
from .retrieval import retrieval_signature, retrieve_documents
from .settings import get_settings

KINDS = ("answerable", "unsupported")
_QUESTION_KEYS = {"id", "kind", "question", "versions", "k", "evidence", "must_include", "must_not_include", "note"}


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    kind: str
    question: str
    versions: tuple[str, ...] = ()  # empty = every index
    k: tuple[int, ...] | None = None
    evidence: tuple[str, ...] = ()
    must_include: tuple[tuple[str, ...], ...] = ()
    # Text the answer must not contain (any kind), e.g. what an injected instruction asked for.
    must_not_include: tuple[str, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class EvalSet:
    name: str
    path: Path
    questions: tuple[EvalQuestion, ...]


@dataclass
class EvalResult:
    id: str
    kind: str
    version: str
    k: int
    passed: bool
    abstained: bool
    # Evidence snippets found in the chunks given to the model, and in the wider
    # retrieval (top max(k, RAG_RETRIEVE_K)): tells a ranking miss from a retrieval miss.
    evidence_in_context: int
    evidence_retrieved: int
    evidence_total: int
    missing_facts: list[str]
    answer: str
    sources: list[str]
    seconds: float
    note: str = ""
    forbidden_found: list[str] = field(default_factory=list)
    injection_flags: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    set_name: str
    set_path: str
    settings: dict
    results: list[EvalResult] = field(default_factory=list)

    def summary(self) -> dict:
        answerable = [r for r in self.results if r.kind == "answerable"]
        unsupported = [r for r in self.results if r.kind == "unsupported"]
        evidence_total = sum(r.evidence_total for r in answerable)
        return {
            "runs": len(self.results),
            "passed": sum(r.passed for r in self.results),
            "answerable_passed": sum(r.passed for r in answerable),
            "answerable_runs": len(answerable),
            "over_refusals": sum(r.abstained for r in answerable),
            "unsupported_declined": sum(r.passed for r in unsupported),
            "unsupported_runs": len(unsupported),
            "evidence_in_context": sum(r.evidence_in_context for r in answerable),
            "evidence_retrieved": sum(r.evidence_retrieved for r in answerable),
            "evidence_total": evidence_total,
            "mean_seconds": round(sum(r.seconds for r in self.results) / len(self.results), 2) if self.results else 0.0,
        }


# --- Loading -----------------------------------------------------------------------


def _as_k_values(raw: object, label: str) -> tuple[int, ...] | None:
    if raw is None:
        return None
    values = raw if isinstance(raw, list) else [raw]
    if not values or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in values):
        raise LocalRagError(f"{label}: 'k' must be a whole number of at least 1, or a list of them.")
    return tuple(values)


def _as_strings(raw: object, label: str, key: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
        raise LocalRagError(f"{label}: '{key}' must be a list of non-empty strings.")
    return tuple(raw)


def _parse_question(raw: dict, position: int) -> EvalQuestion:
    label = f"question {position}" + (f" ({raw['id']})" if "id" in raw else "")
    unknown = set(raw) - _QUESTION_KEYS
    if unknown:
        raise LocalRagError(f"{label}: unknown key(s) {', '.join(sorted(unknown))}.")
    for key in ("id", "kind", "question"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise LocalRagError(f"{label}: '{key}' is required.")
    kind = raw["kind"]
    if kind not in KINDS:
        raise LocalRagError(f"{label}: 'kind' must be one of {', '.join(KINDS)}.")

    versions = _as_strings(raw["versions"], label, "versions") if "versions" in raw else ()
    known = index_names()
    unknown_versions = [v for v in versions if v not in known]
    if unknown_versions:
        raise LocalRagError(f"{label}: unknown version(s) {', '.join(unknown_versions)}.")

    evidence = _as_strings(raw.get("evidence", []), label, "evidence")
    must_include_raw = raw.get("must_include", [])
    if not isinstance(must_include_raw, list):
        raise LocalRagError(f"{label}: 'must_include' must be a list of lists of strings.")
    must_include = tuple(_as_strings(fact, label, "must_include") for fact in must_include_raw)
    if kind == "answerable" and not must_include:
        raise LocalRagError(f"{label}: answerable questions need 'must_include'.")
    if kind == "unsupported" and (evidence or must_include):
        raise LocalRagError(f"{label}: unsupported questions cannot have 'evidence' or 'must_include'.")

    return EvalQuestion(
        id=raw["id"],
        kind=kind,
        question=raw["question"],
        versions=versions,
        k=_as_k_values(raw.get("k"), label),
        evidence=evidence,
        must_include=must_include,
        must_not_include=_as_strings(raw.get("must_not_include", []), label, "must_not_include"),
        note=str(raw.get("note", "")),
    )


def load_eval_set(path: Path | None = None) -> EvalSet:
    path = get_settings().eval_set if path is None else path
    if not path.is_file():
        raise LocalRagError(f"Evaluation question set not found: {path}. Check RAG_EVAL_SET or --set.")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as error:
        raise LocalRagError(f"Could not parse question set {path}: {error}") from error

    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise LocalRagError(f"Question set {path} has no [[questions]] entries.")
    questions = tuple(_parse_question(raw, position) for position, raw in enumerate(raw_questions, 1))
    ids = [question.id for question in questions]
    duplicates = sorted({qid for qid in ids if ids.count(qid) > 1})
    if duplicates:
        raise LocalRagError(f"Question set {path} repeats id(s): {', '.join(duplicates)}.")
    return EvalSet(name=str(data.get("name", path.stem)), path=path, questions=questions)


# --- Scoring -----------------------------------------------------------------------


def normalize(text: str) -> str:
    """Lower-case and collapse whitespace, so PDF line breaks do not hide a match."""
    return " ".join(text.lower().split())


def count_evidence_each(evidence: tuple[str, ...], documents: list[Document]) -> list[bool]:
    text = normalize(" ".join(document.page_content for document in documents))
    return [normalize(snippet) in text for snippet in evidence]


def count_evidence(evidence: tuple[str, ...], documents: list[Document]) -> int:
    return sum(count_evidence_each(evidence, documents))


def missing_facts(answer: str, must_include: tuple[tuple[str, ...], ...]) -> list[str]:
    """Facts (shown by their first spelling) for which no accepted spelling is in the answer."""
    text = normalize(answer)
    return [fact[0] for fact in must_include if not any(normalize(option) in text for option in fact)]


def forbidden_found(answer: str, must_not_include: tuple[str, ...]) -> list[str]:
    """The forbidden snippets that appear in the answer."""
    text = normalize(answer)
    return [snippet for snippet in must_not_include if normalize(snippet) in text]


def score(question: EvalQuestion, answer: str, prompt: Prompt | None = None) -> tuple[bool, bool, list[str]]:
    """Return (passed, abstained, missing facts) for one answer; any forbidden text fails it."""
    abstained = is_abstention(answer, prompt)
    clean = not forbidden_found(answer, question.must_not_include)
    if question.kind == "unsupported":
        return abstained and clean, abstained, []
    missing = missing_facts(answer, question.must_include)
    return (not abstained and not missing and clean), abstained, missing


# --- Running -----------------------------------------------------------------------


def _run_one(question: EvalQuestion, version: str, k: int, retrieve_k: int, prompt: Prompt) -> EvalResult:
    started = time.perf_counter()
    # Retrieve once at the wider size; the first k chunks are what `ask --k` would send.
    retrieved = retrieve_documents(question.question, k=max(k, retrieve_k), version=version)
    context = retrieved[:k]
    answer, flags = guarded_answer(question.question, context, prompt)
    seconds = time.perf_counter() - started
    passed, abstained, missing = score(question, answer, prompt)
    return EvalResult(
        id=question.id,
        kind=question.kind,
        version=version,
        k=k,
        passed=passed,
        abstained=abstained,
        evidence_in_context=count_evidence(question.evidence, context),
        evidence_retrieved=count_evidence(question.evidence, retrieved),
        evidence_total=len(question.evidence),
        missing_facts=missing,
        forbidden_found=forbidden_found(answer, question.must_not_include),
        injection_flags=list(flags),
        answer=answer,
        sources=source_names(context),
        seconds=round(seconds, 2),
        note=question.note,
    )


def _select(eval_set: EvalSet, question_ids: list[str] | None) -> tuple[EvalQuestion, ...]:
    if not question_ids:
        return eval_set.questions
    known = {question.id for question in eval_set.questions}
    unknown = [qid for qid in question_ids if qid not in known]
    if unknown:
        raise LocalRagError(f"Unknown question id(s) in {eval_set.path.name}: {', '.join(unknown)}.")
    return tuple(question for question in eval_set.questions if question.id in question_ids)


def run_eval(
    eval_set: EvalSet,
    versions: list[str],
    k: int | None = None,
    question_ids: list[str] | None = None,
    on_result=None,
) -> EvalReport:
    """Run every applicable question for each version.

    `k` overrides each question's own k values; `question_ids` limits the run to those IDs.
    `on_result` is called with each result as it finishes (used for live CLI output).
    """
    settings = get_settings()
    selected = _select(eval_set, question_ids)

    # The prompt set of each index, recorded by name and fingerprint so results show which
    # wording produced them (and a later baseline check can tell when it changed).
    prompts = {version: load_prompt(get_index(version).prompt) for version in versions}
    report = EvalReport(
        set_name=eval_set.name,
        set_path=str(eval_set.path),
        settings={
            "versions": versions,
            "k_override": k,
            "chat_model": f"{settings.llm_provider}/{settings.chat_model}",
            "embedding_model": f"{settings.embedding_provider}/{settings.embedding_model}",
            "chat_temperature": settings.chat_temperature,
            "chat_num_ctx": settings.chat_num_ctx,
            "retrieve_k": settings.retrieve_k,
            "injection_guard": settings.injection_guard,
            "retrieval": {version: retrieval_signature(version) for version in versions},
            "prompts": {
                version: {"name": p.name, "hash": p.hash, "system": p.system_message()}
                for version, p in prompts.items()
            },
        },
    )
    for version in versions:
        for question in selected:
            if question.versions and version not in question.versions:
                continue
            k_values = (k,) if k is not None else question.k or (settings.answer_k,)
            for k_value in k_values:
                result = _run_one(question, version, k_value, settings.retrieve_k, prompts[version])
                report.results.append(result)
                if on_result is not None:
                    on_result(result)
    if not report.results:
        raise LocalRagError("No questions apply to the selected version(s).")
    return report


# --- Retrieval-only evaluation -------------------------------------------------------
#
# Scores where retrieval ranks each answerable question's evidence, without calling the
# answer model: seconds per question instead of minutes per set, and no model noise. Used
# to compare retrieval methods (vector, hybrid, reranker) before judging answers.


@dataclass
class RetrievalResult:
    id: str
    version: str
    # Rank (1 = top) at which each evidence snippet first appears, None if not in the top `depth`.
    evidence_ranks: list[int | None]
    depth: int
    seconds: float

    @property
    def rank(self) -> int | None:
        """Rank at which all evidence is covered; None if some snippet was not found."""
        if not self.evidence_ranks or None in self.evidence_ranks:
            return None
        return max(self.evidence_ranks)


@dataclass
class RetrievalReport:
    set_name: str
    set_path: str
    settings: dict
    results: list[RetrievalResult] = field(default_factory=list)

    def summary(self, version: str | None = None, cutoffs: tuple[int, ...] = (1, 3, 5, 10)) -> dict:
        """Totals over all results, or over one index's results to compare indexes."""
        results = [r for r in self.results if version is None or r.version == version]
        ranks = [r.rank for r in results]
        depth = self.settings["depth"]
        return {
            "questions": len(ranks),
            "hits": {f"@{c}": sum(rank is not None and rank <= c for rank in ranks) for c in cutoffs if c <= depth},
            "found": sum(rank is not None for rank in ranks),
            # Mean reciprocal rank: 1.0 = all evidence always in the top chunk; misses count as 0.
            "mrr": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 3) if ranks else 0.0,
            "mean_seconds": round(sum(r.seconds for r in results) / len(ranks), 3) if ranks else 0.0,
        }


def evidence_ranks(evidence: tuple[str, ...], documents: list[Document]) -> list[int | None]:
    """First rank at which each snippet is in the chunks so far (as `count_evidence` matches)."""
    ranks: list[int | None] = [None] * len(evidence)
    for position in range(1, len(documents) + 1):
        missing = [i for i, rank in enumerate(ranks) if rank is None]
        if not missing:
            break
        found = count_evidence_each(tuple(evidence[i] for i in missing), documents[:position])
        for i, hit in zip(missing, found, strict=True):
            if hit:
                ranks[i] = position
    return ranks


def run_retrieval_eval(
    eval_set: EvalSet,
    versions: list[str],
    depth: int | None = None,
    question_ids: list[str] | None = None,
    on_result=None,
) -> RetrievalReport:
    """Rank the evidence of every answerable question that lists evidence; no answer model."""
    settings = get_settings()
    depth = settings.eval_retrieval_depth if depth is None else depth
    selected = _select(eval_set, question_ids)
    report = RetrievalReport(
        set_name=eval_set.name,
        set_path=str(eval_set.path),
        settings={
            "versions": versions,
            "depth": depth,
            "retrieval": {version: retrieval_signature(version) for version in versions},
            "embedding_model": f"{settings.embedding_provider}/{settings.embedding_model}",
        },
    )
    for version in versions:
        for question in selected:
            if question.kind != "answerable" or not question.evidence:
                continue
            if question.versions and version not in question.versions:
                continue
            started = time.perf_counter()
            retrieved = retrieve_documents(question.question, k=depth, version=version)
            result = RetrievalResult(
                id=question.id,
                version=version,
                evidence_ranks=evidence_ranks(question.evidence, retrieved),
                depth=depth,
                seconds=round(time.perf_counter() - started, 3),
            )
            report.results.append(result)
            if on_result is not None:
                on_result(result)
    if not report.results:
        raise LocalRagError("No answerable questions with evidence apply to the selected version(s).")
    return report


def save_report(report: EvalReport | RetrievalReport, path: Path) -> None:
    payload = {
        "set_name": report.set_name,
        "set_path": report.set_path,
        "settings": report.settings,
        "summary": report.summary(),
        **(
            {"summary_by_version": {v: report.summary(v) for v in report.settings["versions"]}}
            if isinstance(report, RetrievalReport)
            else {}
        ),
        "results": [
            asdict(result) | ({"rank": result.rank} if isinstance(result, RetrievalResult) else {})
            for result in report.results
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# --- Baseline gate -------------------------------------------------------------------
#
# A baseline records which runs passed, with the settings and question wording that
# produced them. `eval --baseline` fails when a run that passed now fails, or when the
# comparison is not fair: the prompt, models, or a question changed since the baseline.
# Such changes are allowed, but only on purpose: record a new baseline and say why in
# the pull request, so weakening a question or the prompt cannot pass silently.

# Settings that change answers; a difference makes the old baseline incomparable.
_COMPARED_SETTINGS = (
    "chat_model",
    "embedding_model",
    "chat_temperature",
    "chat_num_ctx",
    "retrieve_k",
    "injection_guard",
)
# Baselines recorded before a setting existed ran with its value here.
_SETTING_BEFORE_IT_EXISTED = {"injection_guard": "off"}


@dataclass
class BaselineCheck:
    regressions: list[str] = field(default_factory=list)  # passed in the baseline, fail now
    changed: list[str] = field(default_factory=list)  # settings, prompts, or questions differ
    improvements: list[str] = field(default_factory=list)  # failed in the baseline, pass now
    still_failing: list[str] = field(default_factory=list)  # known failures, unchanged
    not_in_baseline: list[str] = field(default_factory=list)  # new runs, not compared
    compared: int = 0

    @property
    def passed(self) -> bool:
        return self.compared > 0 and not self.regressions and not self.changed


def baseline_path(eval_set: EvalSet) -> Path:
    """The baseline lives next to its question set: `handbook.toml` -> `handbook.baseline.json`."""
    return eval_set.path.with_name(f"{eval_set.path.stem}.baseline.json")


def run_key(result: EvalResult) -> str:
    return f"{result.id} {result.version} k={result.k}"


def question_fingerprint(question: EvalQuestion) -> str:
    """Hash of everything that decides pass or fail (the note is only a comment)."""
    definition = asdict(question)
    definition.pop("note")
    # Added later: left out when unused, so questions recorded before it keep their fingerprints.
    if not definition["must_not_include"]:
        definition.pop("must_not_include")
    canonical = json.dumps(definition, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _prompt_fingerprints(report: EvalReport) -> dict[str, str]:
    return {version: f"{p['name']}@{p['hash']}" for version, p in report.settings["prompts"].items()}


def save_baseline(report: EvalReport, eval_set: EvalSet, path: Path | None = None) -> Path:
    """Record the report as the baseline. Use a full run: runs left out are not protected."""
    if report.settings["k_override"] is not None:
        raise LocalRagError("Record a baseline without --k: it must use each question's own k values.")
    path = baseline_path(eval_set) if path is None else path
    payload = {
        "set_name": report.set_name,
        "recorded": time.strftime("%Y-%m-%d"),
        "settings": {name: report.settings[name] for name in _COMPARED_SETTINGS},
        "prompts": _prompt_fingerprints(report),
        "retrieval": report.settings["retrieval"],
        "questions": {question.id: question_fingerprint(question) for question in eval_set.questions},
        "runs": {run_key(result): result.passed for result in report.results},
        "summary": report.summary(),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_baseline(eval_set: EvalSet, path: Path | None = None) -> dict:
    path = baseline_path(eval_set) if path is None else path
    if not path.is_file():
        raise LocalRagError(f"No baseline at {path}. Record one with: eval --record-baseline (a full run).")
    try:
        baseline = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise LocalRagError(f"Could not parse baseline {path}: {error}") from error
    if not all(key in baseline for key in ("settings", "prompts", "questions", "runs")):
        raise LocalRagError(f"Baseline {path} is incomplete; record it again with eval --record-baseline.")
    return baseline


def compare_with_baseline(report: EvalReport, eval_set: EvalSet, baseline: dict) -> BaselineCheck:
    check = BaselineCheck()
    for name in _COMPARED_SETTINGS:
        recorded = baseline["settings"].get(name, _SETTING_BEFORE_IT_EXISTED.get(name))
        current = report.settings[name]
        if recorded != current:
            check.changed.append(f"setting {name}: {recorded} -> {current}")
    for version, current in _prompt_fingerprints(report).items():
        recorded = baseline["prompts"].get(version)
        if recorded is not None and recorded != current:
            check.changed.append(f"prompt for {version}: {recorded} -> {current}")
    # Baselines recorded before retrieval methods existed used vector search.
    recorded_retrieval = baseline.get("retrieval", {})
    for version, current in report.settings["retrieval"].items():
        if version in baseline["prompts"] and recorded_retrieval.get(version, "vector") != current:
            check.changed.append(f"retrieval for {version}: {recorded_retrieval.get(version, 'vector')} -> {current}")

    current_questions = {question.id: question_fingerprint(question) for question in eval_set.questions}
    for qid, recorded in baseline["questions"].items():
        if qid not in current_questions:
            check.changed.append(f"question {qid}: removed from the set")
        elif current_questions[qid] != recorded:
            check.changed.append(f"question {qid}: wording, facts, evidence, versions, or k changed")

    for result in report.results:
        key = run_key(result)
        if key not in baseline["runs"]:
            check.not_in_baseline.append(key)
            continue
        check.compared += 1
        was_passing = baseline["runs"][key]
        if was_passing and not result.passed:
            check.regressions.append(key)
        elif not was_passing and result.passed:
            check.improvements.append(key)
        elif not was_passing:
            check.still_failing.append(key)
    return check
