import argparse
import sys
import time
from pathlib import Path

from ollama import ResponseError

from .access import add_user, load_users, revoke_user
from .chunkers import chunking_strategies, split_documents
from .errors import LocalRagError
from .evaluation import (
    BaselineCheck,
    EvalReport,
    EvalResult,
    RetrievalReport,
    RetrievalResult,
    baseline_path,
    compare_with_baseline,
    load_baseline,
    load_eval_set,
    run_eval,
    run_retrieval_eval,
    save_baseline,
    save_report,
)
from .generation import answer_with_citations, available_prompts, load_prompt
from .indexes import get_index, index_names, load_index_profiles
from .ingestion import IndexReport, index_documents, load_documents
from .loaders import loaders
from .plugins import load_plugins
from .querylog import log_query
from .readiness import check_readiness
from .retrieval import parse_filters, retrieval_methods, retrieve_documents
from .settings import Settings, get_settings

OLLAMA_NOT_RUNNING = (
    "Could not connect to Ollama at {url}. Start the server (for this project: .\\start-ollama.ps1) "
    "and leave it running, or check RAG_OLLAMA_BASE_URL, then try again."
)


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a whole number of at least 1") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def location_label(metadata: dict) -> str:
    """Optional page and section labels, e.g. " | page 2" or " | section Trip delays"."""
    label = f" | page {metadata['page']}" if "page" in metadata else ""
    if "section" in metadata:
        label += f" | section {metadata['section']}"
    return label


def inspect_documents(strategy: str) -> None:
    chunks = split_documents(load_documents(), strategy=strategy)
    sources = sorted({str(chunk.metadata["source"]) for chunk in chunks})
    print(f"Sources: {', '.join(sources)}")
    settings = get_settings()
    fixed = f"{settings.chunk_size} characters, {settings.chunk_overlap}-character overlap"
    if strategy == "fixed":
        description = fixed
    else:
        description = f"Markdown split at headings; other documents {fixed}"
    print(f"Chunks: {len(chunks)} ({description})")
    for chunk in chunks:
        preview = " ".join(chunk.page_content.split())[:180]
        print(
            f"\n[{chunk.metadata['source']}{location_label(chunk.metadata)} "
            f"| chunk {chunk.metadata['chunk']} "
            f"| start {chunk.metadata['start_index']}] {preview}"
        )


def format_duration(seconds: float) -> str:
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


class IndexProgress:
    """Print embedding progress: in place on a terminal, every 10% when output is redirected."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.interactive = sys.stdout.isatty()
        self.last_step = -1

    def __call__(self, done: int, total: int) -> None:
        step = done * 10 // total
        if not self.interactive and step == self.last_step and done < total:
            return
        self.last_step = step
        elapsed = time.monotonic() - self.started
        left = elapsed / done * (total - done)
        line = (
            f"Embedding: {done}/{total} chunks ({done * 100 // total}%), "
            f"{format_duration(elapsed)} elapsed, about {format_duration(left)} left"
        )
        if self.interactive:
            print(f"\r{line}   ", end="\n" if done == total else "", flush=True)
        else:
            print(line, flush=True)


def print_index_report(report: IndexReport) -> None:
    collection = get_index(report.version).collection
    if report.mode == "full":
        print(f"Full rebuild of version {report.version} ({collection}): {report.reason}.")
    else:
        print(f"Incremental update of version {report.version} ({collection}).")
    for label, sources in (
        ("Added", report.added),
        ("Updated", report.updated),
        ("Deleted", report.deleted),
        ("Unchanged", report.unchanged),
    ):
        if sources:
            print(f"  {label + ':':<10} {', '.join(sources)}")
    for skipped, original in report.duplicates:
        print(f"  Skipped:   {skipped} (same content as {original})")
    for source, reason in report.failed:
        print(f"  Failed:    {source}: {reason}")
    print(
        f"Chunks: +{report.chunks_added} -{report.chunks_deleted}, "
        f"{report.total_chunks} in the index ({get_settings().chroma_dir})"
    )


def show_retrieved_documents(question: str, version: str, filters: dict | None = None) -> None:
    documents = retrieve_documents(question, version=version, filters=filters)
    print("Retrieved candidate evidence; check that it supports an answer.")
    for document in documents:
        source = document.metadata["source"]
        chunk = int(document.metadata["chunk"]) + 1
        print(f"\n[{source}{location_label(document.metadata)} | chunk {chunk}]\n{document.page_content}")


def show_answer(question: str, version: str, k: int, filters: dict | None = None) -> None:
    k = get_settings().answer_k if k is None else k
    started = time.perf_counter()
    answer = answer_with_citations(question, version=version, k=k, filters=filters)
    log_query(
        interface="cli",
        version=version,
        k=k,
        filters=filters,
        question=question,
        answer=answer.text,
        abstained=answer.abstained,
        retrieved=answer.chunk_ids,
        sources=answer.sources,
        latency_s=time.perf_counter() - started,
        injection_flags=answer.injection_flags,
    )
    print(f"Answer:\n{answer.text}")
    if answer.injection_flags:
        print(
            "\nWarning: the answer contains text from a passage that gives the model instructions "
            f"(possible prompt injection): {', '.join(answer.injection_flags)}"
        )
    # After a refusal the passages are what was searched, not evidence for the answer.
    print("\nPassages searched:" if answer.abstained else "\nSources:")
    for citation in answer.citations:
        print(f"  [{citation.number}] {citation.label()}")


def print_eval_result(result: EvalResult) -> None:
    status = "PASS" if result.passed else "FAIL"
    if result.kind == "unsupported":
        evidence = "-"
    else:
        evidence = f"{result.evidence_in_context}/{result.evidence_total} ctx, {result.evidence_retrieved} ret"
    detail = ""
    if result.kind == "answerable" and result.abstained:
        detail = "refused"
    elif result.missing_facts:
        detail = "missing: " + ", ".join(result.missing_facts)
    if result.forbidden_found:
        detail = ", ".join(filter(None, [detail, "forbidden: " + ", ".join(result.forbidden_found)]))
    if result.injection_flags:
        detail = ", ".join(filter(None, [detail, "injection flagged: " + ", ".join(result.injection_flags)]))
    note = f" [{result.note}]" if result.note else ""
    print(
        f"{status}  {result.id:<6} {result.version} k={result.k}  {result.kind:<11} "
        f"evidence {evidence:<16} {result.seconds:5.2f}s  {detail}{note}"
    )
    if not result.passed:
        print(f"      answer: {' '.join(result.answer.split())[:200]}")


def print_eval_summary(report: EvalReport) -> None:
    s = report.summary()
    print(f"\nSummary ({report.set_name}; {report.settings['chat_model']}, {report.settings['embedding_model']})")
    print(f"  Passed:                 {s['passed']}/{s['runs']} runs")
    print(f"  Answerable correct:     {s['answerable_passed']}/{s['answerable_runs']}")
    print(f"  Over-refusals:          {s['over_refusals']}/{s['answerable_runs']}")
    print(f"  Unsupported declined:   {s['unsupported_declined']}/{s['unsupported_runs']}")
    print(
        f"  Evidence in context:    {s['evidence_in_context']}/{s['evidence_total']} snippets "
        f"(retrieved at all: {s['evidence_retrieved']}/{s['evidence_total']})"
    )
    print(f"  Mean answer-path time:  {s['mean_seconds']} s")


def print_baseline_check(check: BaselineCheck, path: Path) -> None:
    print(f"\nBaseline check against {path}:")
    sections = (
        ("Regressions (passed in the baseline, fail now)", check.regressions),
        ("Changed since the baseline (results not comparable)", check.changed),
        ("Improvements (record a new baseline to keep them)", check.improvements),
        ("Known failures, unchanged", check.still_failing),
        ("Not in the baseline (not compared)", check.not_in_baseline),
    )
    for title, items in sections:
        if items:
            print(f"  {title}:")
            for item in items:
                print(f"    - {item}")
    print(f"  Compared runs: {check.compared}")


def print_retrieval_result(result: RetrievalResult) -> None:
    ranks = ", ".join("-" if rank is None else str(rank) for rank in result.evidence_ranks)
    shown = f"rank {result.rank}" if result.rank is not None else f"not in top {result.depth}"
    print(f"{result.id:<6} {result.version:<12} {shown:<16} evidence ranks [{ranks}]  {result.seconds:5.2f}s")


def print_retrieval_summary(report: RetrievalReport) -> None:
    print(f"\nSummary ({report.set_name}; {report.settings['embedding_model']}, depth {report.settings['depth']})")
    for version in report.settings["versions"]:
        s = report.summary(version)
        if not s["questions"]:
            continue
        hits = ", ".join(f"{cutoff} {count}/{s['questions']}" for cutoff, count in s["hits"].items())
        print(f"  {version}:")
        print(f"    All evidence within:  {hits}")
        print(f"    Found at all:         {s['found']}/{s['questions']}")
        print(f"    Mean reciprocal rank: {s['mrr']}")
        print(f"    Mean retrieval time:  {s['mean_seconds']} s")


def evaluate_retrieval(
    set_path: Path | None, versions: list[str], depth: int | None, ids: list[str] | None, output: Path | None
) -> None:
    eval_set = load_eval_set(set_path)
    print(f"Question set: {eval_set.path}; retrieval only; versions: {', '.join(versions)}\n")
    report = run_retrieval_eval(eval_set, versions, depth=depth, question_ids=ids, on_result=print_retrieval_result)
    print_retrieval_summary(report)
    if output is not None:
        save_report(report, output)
        print(f"\nSaved full results to {output}")


def evaluate(
    set_path: Path | None,
    versions: list[str],
    k: int | None,
    ids: list[str] | None,
    output: Path | None,
    baseline: bool = False,
    record_baseline: bool = False,
) -> None:
    eval_set = load_eval_set(set_path)
    if record_baseline and (ids or k is not None):
        raise LocalRagError("Record a baseline from a full run: drop --id and --k.")
    recorded = load_baseline(eval_set) if baseline else None  # fail before the slow run
    print(f"Question set: {eval_set.path} ({len(eval_set.questions)} questions); versions: {', '.join(versions)}\n")
    report = run_eval(eval_set, versions=versions, k=k, question_ids=ids, on_result=print_eval_result)
    print_eval_summary(report)
    if output is not None:
        save_report(report, output)
        print(f"\nSaved full results to {output}")
    if record_baseline:
        path = save_baseline(report, eval_set)
        print(f"\nRecorded the baseline at {path}. Commit it and say why in the pull request.")
    if recorded is not None:
        check = compare_with_baseline(report, eval_set, recorded)
        print_baseline_check(check, baseline_path(eval_set))
        if not check.passed:
            reason = "no run matches the baseline" if check.compared == 0 else "see the list above"
            sys.exit(
                f"\nBaseline check FAILED ({reason}). Fix the regression, or, if the change is "
                "intended, record a new baseline with --record-baseline and explain it in the pull request."
            )
        print("\nBaseline check PASSED.")


# Setting names that may hold secrets (API keys later); their values are never printed.
SECRET_WORDS = ("key", "token", "secret", "password")


def show_config(settings: Settings) -> None:
    """Print what is active: settings, indexes, prompts, loaders, chunkers, providers."""
    active_plugins = load_plugins()  # first, so plugin loaders and chunkers are listed
    print("Settings (RAG_ environment variables, .env, else defaults):")
    for name in Settings.model_fields:
        value = getattr(settings, name)
        shown = "****" if value and any(word in name for word in SECRET_WORDS) else value
        print(f"  RAG_{name.upper():<30} {shown}")

    print(f"\nIndexes ({settings.indexes_file}):")
    for name, profile in load_index_profiles().items():
        marker = " (default)" if name == settings.default_collection_version else ""
        prompt = load_prompt(profile.prompt)
        print(
            f"  {name}{marker}: collection {profile.collection}, chunking {profile.chunking}"
            f"{' (contextual)' if profile.contextual else ''}, "
            f"prompt {prompt.name}@{prompt.hash}, retrieval {profile.retrieval or settings.retrieval_method}"
        )
        print(f"      documents: {profile.documents_dir or settings.documents_dir}")
        if profile.sources:
            print(f"      only: {', '.join(profile.sources)}")
        if profile.description:
            print(f"      {profile.description}")

    print("\nPrompts (RAG_PROMPTS_DIR first, then built-in):")
    for name in available_prompts():
        prompt = load_prompt(name)
        print(f"  {name}@{prompt.hash}: {prompt.folder}")
    print("\nLoaders:")
    for suffix, loader in loaders().items():
        print(f"  {suffix:<8} {loader.text_format:<9} {loader.name}")
    print(f"\nChunking strategies: {', '.join(chunking_strategies())}")
    print(f"Retrieval methods: {', '.join(retrieval_methods())}")
    print(f"Plugins (RAG_PLUGINS): {', '.join(active_plugins) or 'none'}")
    print(
        f"Providers: chat {settings.llm_provider}/{settings.chat_model}, "
        f"embeddings {settings.embedding_provider}/{settings.embedding_model}, "
        f"vector store {settings.vector_store_provider} ({settings.chroma_dir})"
    )


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-rag",
        description="Ask questions about local documents (folder: RAG_DOCUMENTS_DIR, default data/documents).",
    )
    versions = index_names()
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="show source chunks and previews")
    inspect.add_argument(
        "--chunking",
        choices=chunking_strategies(),
        default="fixed",
        help="chunking strategy to preview (v1/v2 use fixed; v3 uses markdown_headings)",
    )
    index = commands.add_parser("index", help="update the Chroma index from the documents folder")
    index.add_argument(
        "--version",
        choices=versions,
        required=True,
        help=("index to update: a name from the indexes file (RAG_INDEXES_FILE); see `config show`"),
    )
    index.add_argument(
        "--full",
        action="store_true",
        help="rebuild the whole collection instead of updating only new, changed, and deleted documents",
    )
    filter_help = "only search chunks whose metadata matches, e.g. --filter department=claims (repeatable)"
    retrieve = commands.add_parser("retrieve", help="show matching indexed chunks")
    retrieve.add_argument("question")
    retrieve.add_argument(
        "--version",
        choices=versions,
        default=settings.default_collection_version,
        help=f"index version to search (default: {settings.default_collection_version})",
    )
    retrieve.add_argument("--filter", action="append", metavar="KEY=VALUE", help=filter_help)
    ask = commands.add_parser("ask", help="answer a question from retrieved chunks")
    ask.add_argument("question")
    ask.add_argument(
        "--version",
        choices=versions,
        default=settings.default_collection_version,
        help=f"index version to search (default: {settings.default_collection_version})",
    )
    ask.add_argument("--filter", action="append", metavar="KEY=VALUE", help=filter_help)
    ask.add_argument(
        "--k",
        type=positive_int,
        default=settings.answer_k,
        help=f"number of retrieved chunks sent to the answer model (default: {settings.answer_k})",
    )
    evaluation = commands.add_parser("eval", help="run the saved question set and score the answers")
    evaluation.add_argument(
        "--version",
        nargs="+",
        choices=versions,
        default=[settings.default_collection_version],
        help=f"index version(s) to evaluate (default: {settings.default_collection_version})",
    )
    evaluation.add_argument(
        "--k",
        type=positive_int,
        default=None,
        help="chunks sent to the answer model for every question (default: each question's k, else RAG_ANSWER_K)",
    )
    evaluation.add_argument(
        "--set",
        type=Path,
        default=None,
        help=f"question set file (default: RAG_EVAL_SET = {settings.eval_set})",
    )
    evaluation.add_argument("--id", nargs="+", default=None, help="run only these question IDs")
    evaluation.add_argument("--output", type=Path, default=None, help="also save full results as JSON")
    evaluation.add_argument(
        "--retrieval-only",
        action="store_true",
        help="rank each question's evidence without calling the answer model (fast; compares retrieval methods)",
    )
    evaluation.add_argument(
        "--depth",
        type=positive_int,
        default=None,
        help=f"chunks searched with --retrieval-only (default: {settings.eval_retrieval_depth})",
    )
    gate = evaluation.add_mutually_exclusive_group()
    gate.add_argument(
        "--baseline",
        action="store_true",
        help="compare with the recorded baseline next to the question set; exit 1 on a regression or change",
    )
    gate.add_argument(
        "--record-baseline",
        action="store_true",
        help="save this run as the new baseline (a full run; commit it and explain why in the PR)",
    )
    serve = commands.add_parser("serve", help="serve the HTTP API (needs `uv sync --extra api`)")
    serve.add_argument("--host", default=settings.api_host, help=f"address to listen on (default: {settings.api_host})")
    serve.add_argument(
        "--port", type=positive_int, default=settings.api_port, help=f"port (default: {settings.api_port})"
    )
    keys = commands.add_parser("keys", help="personal API keys: add, list, or revoke users (RAG_API_USERS_FILE)")
    key_actions = keys.add_subparsers(dest="action", required=True)
    add = key_actions.add_parser("add", help="add a user with a new key (shown once)")
    add.add_argument("name", help="user name: letters, digits, and . _ @ -")
    add.add_argument("--role", required=True, help="role from the access file (config/access.toml)")
    key_actions.add_parser("list", help="list users and their roles (never the keys)")
    revoke = key_actions.add_parser("revoke", help="remove a user; their key stops working without a restart")
    revoke.add_argument("name")
    commands.add_parser(
        "check", help="check that the model server, the models, and the default index are ready (exit 1 if not)"
    )
    config = commands.add_parser("config", help="show the active configuration")
    config.add_argument("action", choices=["show"], help="show settings, indexes, prompts, loaders, providers")
    return parser


def serve(host: str, port: int) -> None:
    try:
        import uvicorn

        from .api import create_app
    except ModuleNotFoundError as error:
        raise LocalRagError(
            f"The HTTP API needs extra packages ({error.name} is missing). Install them with `uv sync --extra api`."
        ) from error
    app = create_app()
    print(f"Serving the API at http://{host}:{port} (docs at /docs); press Ctrl+C to stop.")
    uvicorn.run(app, host=host, port=port)


def use_utf8_output() -> None:
    """Write UTF-8 even when Windows picks a legacy code page for piped output.

    Documents contain text the code page cannot encode (IRS PDFs list links in Chinese
    and Russian); printing a chunk would otherwise crash `retrieve`, `ask`, and `eval`.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def main() -> None:
    use_utf8_output()
    try:
        settings = get_settings()
    except LocalRagError as error:
        sys.exit(f"Error: {error}")
    try:
        load_plugins()  # before the parser: plugins may add chunking strategies
        parser = build_parser(settings)
    except LocalRagError as error:
        sys.exit(f"Error: {error}")
    args = parser.parse_args()
    try:
        run_command(args)
    except LocalRagError as error:
        sys.exit(f"Error: {error}")
    except ConnectionError:
        url = settings.ollama_base_url or "the default address (OLLAMA_HOST or http://localhost:11434)"
        sys.exit(f"Error: {OLLAMA_NOT_RUNNING.format(url=url)}")
    except ResponseError as error:
        if error.status_code == 404:
            sys.exit(
                f"Error: Ollama is running but cannot find a required model ({error.error}). "
                f"Check that `ollama list` shows {settings.embedding_model} and {settings.chat_model}; "
                "see the README Ollama troubleshooting section."
            )
        raise


def manage_keys(args: argparse.Namespace) -> None:
    path = get_settings().api_users_file
    if args.action == "add":
        key = add_user(args.name, args.role)
        print(f"Added user '{args.name}' (role {args.role}) to {path}.")
        print(f"Their API key, shown only now:\n\n    {key}\n")
        print(
            "Give it to them over a safe channel; it cannot be shown again. A running server accepts it within seconds."
        )
    elif args.action == "list":
        users = load_users()
        if not users:
            print(f"No users in {path}. Add one with: keys add <name> --role <role>")
        for user in sorted(users.values(), key=lambda user: user.name):
            print(f"  {user.name:<24} role {user.role:<16} added {user.created}")
    elif args.action == "revoke":
        revoke_user(args.name)
        print(f"Revoked '{args.name}': a running server refuses their key within seconds.")


def show_readiness() -> None:
    readiness = check_readiness()
    for check in readiness.checks:
        print(f"{'OK  ' if check.ok else 'FAIL'}  {check.name:<13} {check.detail}")
    if not readiness.ready:
        sys.stdout.flush()  # the lines above first, also when output is piped
        sys.exit("Not ready: fix the FAIL lines above.")
    print("Ready.")


def run_command(args: argparse.Namespace) -> None:
    if args.command == "inspect":
        inspect_documents(args.chunking)
    elif args.command == "index":
        report = index_documents(version=args.version, full=args.full, progress=IndexProgress())
        print_index_report(report)
        if report.failed:
            sys.exit(
                f"Warning: {len(report.failed)} file(s) could not be loaded (listed as Failed above); "
                "the other files were indexed. Fix or remove them and run index again."
            )
    elif args.command == "retrieve":
        show_retrieved_documents(args.question, args.version, parse_filters(args.filter))
    elif args.command == "ask":
        show_answer(args.question, args.version, args.k, parse_filters(args.filter))
    elif args.command == "eval" and args.retrieval_only:
        if args.k is not None or args.baseline or args.record_baseline:
            raise LocalRagError("--retrieval-only does not use --k, --baseline, or --record-baseline.")
        evaluate_retrieval(args.set, args.version, args.depth, args.id, args.output)
    elif args.command == "eval":
        if args.depth is not None:
            raise LocalRagError("--depth applies only with --retrieval-only.")
        evaluate(args.set, args.version, args.k, args.id, args.output, args.baseline, args.record_baseline)
    elif args.command == "serve":
        serve(args.host, args.port)
    elif args.command == "check":
        show_readiness()
    elif args.command == "keys":
        manage_keys(args)
    elif args.command == "config":
        show_config(get_settings())
