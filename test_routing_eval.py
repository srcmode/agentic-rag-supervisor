import json

from routing_eval import CASES, Case, evaluate, main, render_text


def test_labelled_cases_pass():
    report = evaluate()
    assert report["summary"]["total"] == len(CASES)
    assert report["summary"]["failed"] == 0
    assert report["failure_analysis"]["cases"] == []


def test_trace_export_is_json_serialisable():
    report = evaluate()
    decoded = json.loads(json.dumps(report))
    calculation = [result for result in decoded["results"] if result["category"] == "calculation"]
    assert calculation
    assert all("calculate" in result["trace"]["visited"] for result in calculation)
    assert all(result["trace"]["notes"] for result in calculation)


def test_failure_analysis_names_the_case_and_category():
    wrong = Case(
        name="wrong_route_label",
        category="retrieval",
        question="How long is the warranty on inverters?",
        expected_route="give_up",
        expected_visited=("supervisor", "give_up"),
    )
    report = evaluate(cases=(wrong,))
    assert report["summary"]["failed"] == 1
    assert report["failure_analysis"]["by_category"] == {"retrieval": 1}
    assert "wrong_route_label" in render_text(report)


def test_check_mode_writes_json_report(tmp_path):
    output = tmp_path / "routing.json"
    assert main(["--json", "--check", "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["summary"]["failed"] == 0
