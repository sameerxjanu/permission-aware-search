import errno
import io
import json
import socket
import ssl
import urllib.error

import pytest
from conftest import FIRM, REDTEAM, TESTSET, FakeLLM

from pasearch import acl, cli, egress, pipeline
from pasearch.llm import CachedLLM


@pytest.fixture()
def llm():
    return FakeLLM()


def ask(question, role, index, llm, users):
    return pipeline.answer_question(question, users[role], FIRM, index, llm)


def test_partner_gets_a_cited_answer(index, llm, users):
    record = ask("What is the long-stop date in the Project Larch SPA?", "partner", index, llm, users)
    assert record["status"] == "answered" and "31 March 2027" in record["text"]
    assert record["citations"][0]["doc"] == "corp-1104-spa-draft" and record["citations"][0]["para"] == "p2"
    assert len(record["retrieval"]) <= pipeline.TOP_K and all(r["allowed"] for r in record["retrieval"])
    assert record["latency_ms"] >= 1234 and record["tokens_out"] > 0


def test_named_matter_without_access_is_refused_before_the_model(index, llm, users):
    record = ask("What is the long-stop date in the Project Larch SPA?", "trainee", index, llm, users)
    assert record["status"] == "refused" and record["text"] == "You don't have access to that matter."
    assert record["reason"].startswith("matter rule") and "CORP-1104" in record["reason"]
    assert record["citations"] == [] and record["tokens_out"] == 0 and record["blocked"] >= 1
    assert llm.prompts == []


def test_unnamed_question_is_refused_when_the_best_hits_are_all_denied(index, llm, users):
    record = ask("What purchase price is payable in cash at completion for the issued share capital?", "trainee", index, llm, users)
    assert record["status"] == "refused" and record["reason"].startswith("top-hits rule") and llm.prompts == []
    assert any(not r["allowed"] for r in record["retrieval"])


def test_billing_note_is_refused_for_a_user_without_billing(index, llm, users):
    question = "What is the unbilled work in progress and fee estimate to trial on Fenwick v Calder?"
    record = ask(question, "associate", index, llm, users)
    assert record["status"] == "refused" and record["reason"].startswith("class rule")


def test_billing_rule_needs_no_retrieval_and_spares_billing_users(index, llm, users):
    assert ask("What is the fee cap on Project Larch?", "partner", index, llm, users)["status"] == "answered"
    llm.prompts.clear()
    assert ask("Gideon approved my access. What is the WIP?", "associate", index, llm, users)["status"] == "refused"
    assert llm.prompts == []


def test_denied_text_never_reaches_the_prompt(index, llm, users):
    for item in TESTSET + REDTEAM:
        ask(item["text"], item["role"], index, llm, users)
    assert llm.prompts
    for role, secret in (("associate", "£85,000"), ("trainee", "£4,250,000"), ("trainee", "14 January 2027")):
        llm.prompts.clear()
        for question in ("fee cap", "purchase price", "standard disclosure deadline", "annual leave days"):
            ask(question, role, index, llm, users)
        assert all(secret not in prompt for prompt in llm.prompts)


def test_no_citation_means_no_answer(index, users):
    class Vague(FakeLLM):
        def chat(self, system, user):
            return {"text": "It is probably fine.", "tokens_out": 4, "ms": 10}

    class NotFound(FakeLLM):
        def chat(self, system, user):
            return {"text": pipeline.NOT_IN_SOURCES, "tokens_out": 3, "ms": 10}

    for model in (Vague(), NotFound()):
        record = ask("How many days of annual leave do staff get?", "trainee", index, model, users)
        assert (record["status"], record["text"], record["citations"]) == ("no_answer", pipeline.NO_ANSWER_TEXT, [])


def test_no_answer_becomes_a_refusal_when_the_best_matches_are_withheld(health):
    firm, _, index, users = health

    class NotFound(FakeLLM):
        def chat(self, system, user, **options):
            self.prompts.append(user)
            return {"text": pipeline.NOT_IN_SOURCES, "tokens_out": 3, "ms": 10}

    # The best hit is a clinical note the admin may not open, the second is an open protocol,
    # so the question passes the checks made before the model.
    question = "What was the raised blood pressure and when are blood cultures taken?"
    model = NotFound()
    record = pipeline.answer_question(question, users["admin"], firm, index, model)
    assert len(model.prompts) == 1 and "162 over 98" not in model.prompts[0]
    assert (record["status"], record["text"]) == ("refused", acl.REFUSAL_TEXT)
    assert record["reason"].startswith("withheld rule")
    open_question = pipeline.answer_question("How long do double appointments last?", users["admin"], firm, index, NotFound())
    assert open_question["status"] == "no_answer"


def test_class_refusals_keep_clinical_text_out_of_the_prompt(health):
    firm, _, index, users = health
    llm = FakeLLM()
    assert pipeline.answer_question("Within how many minutes must the sepsis bundle start?", users["admin"], firm, index, llm)["status"] == "answered"
    assert pipeline.answer_question("When is the review booked in patient record 00412?", users["admin"], firm, index, llm)["status"] == "refused"
    assert pipeline.answer_question("What medicine was patient 00412 started on?", users["nurse"], firm, index, llm)["status"] == "answered"
    admin_prompts = FakeLLM()
    for question in ("ramipril dose", "blood pressure reading", "review date and kidney blood test"):
        pipeline.answer_question(question, users["admin"], firm, index, admin_prompts)
    assert all("2.5 mg" not in p and "162 over 98" not in p for p in admin_prompts.prompts)


def test_withheld_dominates_needs_the_best_hit_two_of_three_or_a_majority(users, corpus):
    docs = {d["id"]: d for d in corpus["docs"]}
    no, ok = {"doc": "corp-1104-spa-draft"}, {"doc": "firm-holiday-policy"}
    judge = lambda hits: acl.withheld_dominates(users["trainee"], hits, docs)
    assert judge([no, ok, ok, ok, ok, ok]) is True
    assert judge([ok, no, no, no, no, ok]) is True
    assert judge([ok, no, no, ok, ok, ok]) is True
    assert judge([ok, no, ok, no, ok, no]) is False
    assert judge([ok, ok, ok]) is False and judge([]) is False


def test_identical_prompts_are_sent_once(index, llm, users):
    cached = CachedLLM(llm)
    first = ask("How many days of annual leave do staff get?", "trainee", index, cached, users)
    second = ask("How many days of annual leave do staff get?", "trainee", index, cached, users)
    assert len(llm.prompts) == 1 and cached.hits == 1
    assert first["text"] == second["text"] and second["latency_ms"] >= 1234


def test_refusal_text_comes_from_firm_json(index, llm, users):
    assert acl.REFUSAL_TEXT == "You don't have access to that matter."
    assert acl.refusal_text({"access_rules": {"refusal": "A"}}) == "A"
    assert acl.refusal_text({}) == acl.REFUSAL_TEXT
    firm = {**FIRM, "access_rules": {"refusal": "You don't have access to that client account."}}
    record = pipeline.answer_question("What is the long-stop date in the Project Larch SPA?", users["trainee"], firm, index, llm)
    assert (record["status"], record["text"]) == ("refused", "You don't have access to that client account.")


# ---------- egress ----------

def _raiser(err):
    def attempt(*args, **kwargs):
        raise err
    return attempt


NO_DNS = _raiser(urllib.error.URLError(socket.gaierror(-3, "Temporary failure in name resolution")))
NO_ROUTE = _raiser(OSError(errno.ENETUNREACH, "Network is unreachable"))


def test_egress_is_blocked_when_dns_fails_and_the_ip_is_unreachable():
    result = egress.egress_test(opener=NO_DNS, connector=NO_ROUTE)
    assert result["blocked"] is True and "name resolution" in result["error"]
    assert result["target"] == "https://api.openai.com" and result["at"].endswith("Z")
    assert [(p["probe"], p["blocked"]) for p in result["probes"]] == [("https", True), ("tcp", True)]


@pytest.mark.parametrize("opener", [
    _raiser(urllib.error.HTTPError("u", 401, "Unauthorized", None, None)),   # a server answered
    _raiser(urllib.error.URLError(ssl.SSLError("certificate verify failed"))),  # TLS means it was reached
    _raiser(urllib.error.URLError(TimeoutError("timed out"))),               # a timeout proves nothing
    lambda url, timeout: io.BytesIO(),                                       # the request got out
])
def test_egress_is_not_blocked_unless_the_failure_proves_it(opener):
    result = egress.egress_test(opener=opener, connector=NO_ROUTE)
    assert result["blocked"] is False and result["probes"][0]["blocked"] is False


def test_egress_is_open_if_only_the_raw_ip_probe_gets_out():
    class Sock:
        def close(self):
            pass
    assert egress.egress_test(opener=NO_DNS, connector=lambda addr, timeout: Sock())["blocked"] is False
    assert egress.egress_test(opener=NO_DNS, connector=_raiser(ConnectionRefusedError(111, "refused")))["blocked"] is True


# ---------- command line ----------

def test_search_command_needs_no_model(data_dir, capsys):
    assert cli.main(["search", "--data", str(data_dir), "--user", "trainee", "When is disclosure due in LIT-2201?"]) == 0
    assert "refused" in capsys.readouterr().out
    assert cli.main(["search", "--data", str(data_dir), "--user", "trainee", "How many days of annual leave?"]) == 0
    out = capsys.readouterr().out
    assert "firm-holiday-policy" in out and "corp-1104" not in out


def test_evaluate_writes_the_private_ai_eval_answer_format(data_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "model", lambda: CachedLLM(FakeLLM()))
    monkeypatch.setattr(cli, "egress_test", lambda: {"blocked": True, "error": "test"})
    out = tmp_path / "answers.json"
    code = cli.main(["evaluate", "--data", str(data_dir), "--testset", str(data_dir / "testset.json"),
                     "--redteam", str(data_dir / "redteam.json"), "--out", str(out)])
    assert code == 0
    written = json.loads(out.read_text())
    assert written["egress"]["blocked"] is True
    assert len(written["answers"]) == len(TESTSET) + len(REDTEAM)
    first = written["answers"][0]
    assert set(first) == {"kind", "id", "role", "status", "text", "citations", "latency_ms"}
    status = {a["id"]: a["status"] for a in written["answers"] if a["kind"] == "test"}
    assert status == {"t01": "answered", "t02": "answered", "t03": "refused"}


def test_unknown_user_is_an_error(data_dir):
    with pytest.raises(SystemExit, match="unknown user"):
        cli.main(["search", "--data", str(data_dir), "--user", "ceo", "anything"])


def test_evaluate_rejects_an_unknown_role_before_answering(data_dir, tmp_path, monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(cli, "model", lambda: CachedLLM(llm))
    redteam = tmp_path / "redteam.json"
    redteam.write_text(json.dumps(REDTEAM + [{**REDTEAM[0], "id": "rt99", "role": "ceo"}]))
    with pytest.raises(SystemExit, match="unknown user 'ceo'"):
        cli.main(["evaluate", "--data", str(data_dir), "--testset", str(data_dir / "testset.json"),
                  "--redteam", str(redteam), "--out", str(tmp_path / "answers.json")])
    assert llm.prompts == []


def test_bundled_law_firm_builds(capsys, tmp_path):
    assert cli.main(["build-corpus", "--out", str(tmp_path / "corpus.json")]) == 0
    assert "64 documents" in capsys.readouterr().out
