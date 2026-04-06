import json

from neurosymbol.verifiers import (
    PythonSyntaxVerifier,
    PythonExecutionVerifier,
    JSONVerifier,
    SQLVerifier,
    NoEmptyVerifier,
    RegexVerifier,
    Verdict,
    run_verifiers,
)


class TestPythonSyntaxVerifier:
    def test_valid_python(self):
        v = PythonSyntaxVerifier()
        r = v.verify("x = 1 + 2\nprint(x)")
        assert r.passed
        assert r.verdict == Verdict.PASS

    def test_invalid_python(self):
        v = PythonSyntaxVerifier()
        r = v.verify("def foo(\n")
        assert not r.passed
        assert r.verdict == Verdict.FAIL
        assert "Syntax error" in r.message

    def test_empty_string(self):
        v = PythonSyntaxVerifier()
        r = v.verify("")
        assert not r.passed


class TestPythonExecutionVerifier:
    def test_successful_execution(self):
        v = PythonExecutionVerifier(timeout=5.0)
        r = v.verify("print('hello')")
        assert r.passed

    def test_failed_execution(self):
        v = PythonExecutionVerifier(timeout=5.0)
        r = v.verify("1 / 0")
        assert not r.passed

    def test_timeout(self):
        v = PythonExecutionVerifier(timeout=1.0)
        r = v.verify("import time; time.sleep(10)")
        assert not r.passed
        assert "timed out" in r.message


class TestJSONVerifier:
    def test_valid_json(self):
        v = JSONVerifier()
        r = v.verify('{"key": "value"}')
        assert r.passed
        assert r.details["type"] == "dict"

    def test_valid_json_array(self):
        v = JSONVerifier()
        r = v.verify("[1, 2, 3]")
        assert r.passed

    def test_invalid_json(self):
        v = JSONVerifier()
        r = v.verify("{broken json")
        assert not r.passed
        assert "Invalid JSON" in r.message


class TestSQLVerifier:
    def test_valid_select(self):
        v = SQLVerifier()
        r = v.verify("CREATE TABLE users (id INT); SELECT * FROM users WHERE id = 1")
        assert r.passed

    def test_valid_multi_statement(self):
        v = SQLVerifier()
        r = v.verify("CREATE TABLE t (id INT); INSERT INTO t VALUES (1)")
        assert r.passed

    def test_invalid_sql(self):
        v = SQLVerifier()
        r = v.verify("SELECTT * FROM nowhere")
        assert not r.passed


class TestNoEmptyVerifier:
    def test_non_empty(self):
        v = NoEmptyVerifier(min_length=5)
        r = v.verify("hello world")
        assert r.passed

    def test_too_short(self):
        v = NoEmptyVerifier(min_length=10)
        r = v.verify("hi")
        assert not r.passed

    def test_whitespace_only(self):
        v = NoEmptyVerifier(min_length=1)
        r = v.verify("   ")
        assert not r.passed


class TestRegexVerifier:
    def test_matches(self):
        v = RegexVerifier(r"def \w+", "function definition")
        r = v.verify("def hello(): pass")
        assert r.passed

    def test_no_match(self):
        v = RegexVerifier(r"def \w+", "function definition")
        r = v.verify("x = 1")
        assert not r.passed


class TestRunVerifiers:
    def test_all_pass(self):
        results = run_verifiers(
            '{"key": "value"}',
            [JSONVerifier(), NoEmptyVerifier(min_length=1)],
        )
        assert all(r.passed for r in results)
        assert len(results) == 2

    def test_stop_on_first_fail(self):
        results = run_verifiers(
            "",
            [NoEmptyVerifier(min_length=10), JSONVerifier()],
            stop_on_first_fail=True,
        )
        assert len(results) == 1
        assert not results[0].passed

    def test_continue_on_fail(self):
        results = run_verifiers(
            "not json",
            [JSONVerifier(), NoEmptyVerifier(min_length=1)],
            stop_on_first_fail=False,
        )
        assert len(results) == 2
        assert not results[0].passed
        assert results[1].passed
