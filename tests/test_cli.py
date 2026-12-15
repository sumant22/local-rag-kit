import argparse
import os
import subprocess
import sys

import pytest

from local_rag import cli, generation
from local_rag.errors import LocalRagError


def test_positive_int():
    assert cli.positive_int("3") == 3
    for bad in ("0", "-1", "two"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli.positive_int(bad)


def test_library_errors_become_one_line_messages(monkeypatch: pytest.MonkeyPatch):
    def fail(_args):
        raise LocalRagError("No local index found.")

    monkeypatch.setattr(cli, "run_command", fail)
    monkeypatch.setattr(sys, "argv", ["local-rag", "retrieve", "question"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == "Error: No local index found."


def test_unreachable_ollama_names_the_url(monkeypatch: pytest.MonkeyPatch, configure):
    configure(ollama_base_url="http://example.invalid:11434")

    def fail(_args):
        raise ConnectionError

    monkeypatch.setattr(cli, "run_command", fail)
    monkeypatch.setattr(sys, "argv", ["local-rag", "ask", "question"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert "http://example.invalid:11434" in str(exit_info.value.code)


def test_inspect_runs_offline(handbook, capsys: pytest.CaptureFixture[str]):
    cli.inspect_documents("fixed")
    output = capsys.readouterr().out
    assert "Sources: handbook.md" in output
    assert "chunk 0" in output


def test_eval_arguments_parse(configure):
    parser = cli.build_parser(configure())
    args = parser.parse_args(["eval", "--version", "v2", "v3", "--k", "3", "--id", "E1", "E5"])
    assert (args.version, args.k, args.id) == (["v2", "v3"], 3, ["E1", "E5"])


def test_eval_gate_flags_parse_and_exclude_each_other(configure):
    parser = cli.build_parser(configure())
    assert parser.parse_args(["eval", "--baseline"]).baseline
    assert parser.parse_args(["eval", "--record-baseline"]).record_baseline
    with pytest.raises(SystemExit):
        parser.parse_args(["eval", "--baseline", "--record-baseline"])


def test_eval_gate_records_then_exits_nonzero_on_a_regression(tmp_path, monkeypatch, capsys):
    from langchain_core.documents import Document

    from local_rag import evaluation

    question_set = tmp_path / "set.toml"
    question_set.write_text(
        '[[questions]]\nid = "A"\nkind = "answerable"\nquestion = "How long?"\nmust_include = [["twelve"]]\n',
        encoding="utf-8",
    )
    answer = {"text": "Twelve hours."}
    chunk = Document(page_content="twelve hours", metadata={"source": "h.md", "chunk": 0})
    monkeypatch.setattr(evaluation, "retrieve_documents", lambda question, k, version: [chunk])
    monkeypatch.setattr(generation, "generate_answer", lambda question, documents, prompt: answer["text"])

    with pytest.raises(LocalRagError, match="full run"):
        cli.evaluate(question_set, ["v2"], None, ["A"], None, record_baseline=True)
    cli.evaluate(question_set, ["v2"], None, None, None, record_baseline=True)
    assert (tmp_path / "set.baseline.json").is_file()
    cli.evaluate(question_set, ["v2"], None, None, None, baseline=True)
    assert "Baseline check PASSED" in capsys.readouterr().out

    answer["text"] = "Not sure."
    with pytest.raises(SystemExit, match="Baseline check FAILED"):
        cli.evaluate(question_set, ["v2"], None, None, None, baseline=True)
    assert "A v2 k=1" in capsys.readouterr().out


def test_format_duration():
    assert [cli.format_duration(s) for s in (5, 75, 3725)] == ["5s", "1m15s", "1h02m"]


def test_redirected_progress_prints_every_ten_percent(capsys: pytest.CaptureFixture[str]):
    progress = cli.IndexProgress()
    progress.interactive = False
    for done in range(1, 101):
        progress(done, 100)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 11  # 1%, then 10%, 20%, ... 100%
    assert lines[-1].startswith("Embedding: 100/100 chunks (100%)")


def test_index_with_failed_files_exits_nonzero(handbook, documents_dir, fake_embeddings, monkeypatch, capsys):
    (documents_dir / "broken.pdf").write_bytes(b"not a pdf")
    monkeypatch.setattr(sys, "argv", ["local-rag", "index", "--version", "v2"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert "1 file(s) could not be loaded" in str(exit_info.value.code)
    assert "Failed:    broken.pdf" in capsys.readouterr().out


def test_config_show_lists_what_is_active(capsys: pytest.CaptureFixture[str], configure):
    settings = configure(chat_model="llama3.1:8b")
    cli.show_config(settings)
    output = capsys.readouterr().out
    assert "RAG_CHAT_MODEL" in output and "llama3.1:8b" in output
    assert "v2 (default): collection cedar_handbook_v2, chunking fixed, prompt default@" in output
    assert "only: travel_handbook.md" in output
    assert ".docx    markdown" in output and ".pdf     plain" in output
    assert "Chunking strategies: fixed, markdown_headings" in output


def test_config_show_hides_secret_values(capsys: pytest.CaptureFixture[str], configure, monkeypatch):
    settings = configure()
    monkeypatch.setattr(cli, "SECRET_WORDS", ("model",))  # pretend model names were secrets
    cli.show_config(settings)
    output = capsys.readouterr().out
    assert "qwen2.5:7b" not in output.split("Indexes")[0]
    assert "****" in output


def test_piped_output_with_a_legacy_code_page_does_not_crash(tmp_path):
    # On Windows, piped output used cp1252 and printing a chunk with Chinese text crashed.
    documents = tmp_path / "documents"
    documents.mkdir()
    text = "# Links\n\nIRS.gov/Chinese (中文) and IRS.gov/Russian (Pусский).\n"
    (documents / "links.md").write_text(text, encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "RAG_DOCUMENTS_DIR": str(documents)}
    result = subprocess.run(
        [sys.executable, "-m", "local_rag", "inspect"], capture_output=True, env=env, cwd=tmp_path, check=False
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    assert "中文" in result.stdout.decode("utf-8")
