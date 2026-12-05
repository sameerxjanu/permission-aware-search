import pytest

from conftest import FIRM
from pasearch import acl
from pasearch.corpus import CorpusError, build_corpus, parse_doc, split_paragraphs

MATTERS = FIRM["matters"]


def test_paragraphs_are_numbered_and_front_matter_is_kept(corpus):
    doc = next(d for d in corpus["docs"] if d["id"] == "corp-1104-spa-draft")
    assert [p["id"] for p in doc["paragraphs"]] == ["p1", "p2", "p3"]
    assert doc["paragraphs"][1]["text"].startswith("The long-stop date")
    assert (doc["group"], doc["matter"], doc["type"], doc["date"]) == ("corp", "CORP-1104", "contract", "2026-09-14")
    assert corpus["n_docs"] == 6 and corpus["n_paragraphs"] == 13


def test_billing_class_and_missing_matter_survive_the_build(corpus):
    docs = {d["id"]: d for d in corpus["docs"]}
    assert docs["lit-2201-billing-note"]["class"] == "billing"
    assert "matter" not in docs["firm-holiday-policy"]


def test_wrapped_lines_join_into_one_paragraph():
    doc = parse_doc("---\nid: a\ntitle: T\ntype: memo\ngroup: firm\ndate: 2026-01-02\nauthor: A\nlabel: L\n---\nOne\nstill one.\n\n\nTwo.\n", "a.md")
    assert [p["text"] for p in doc["paragraphs"]] == ["One still one.", "Two."]


@pytest.mark.parametrize("text, message", [
    ("no front matter here", "no YAML front matter"),
    ("---\nid: b\ntitle: T\ntype: memo\ngroup: firm\ndate: 2026-01-02\nauthor: A\nlabel: L\n---\nText.", "does not equal the filename"),
    ("---\nid: a\ntitle: T\ntype: memo\ngroup: corp\ndate: 2026-01-02\nauthor: A\nlabel: L\n---\nText.", "needs a matter"),
    ("---\nid: a\ntitle: T\ntype: memo\ngroup: tax\ndate: 2026-01-02\nauthor: A\nlabel: L\n---\nText.", "unknown group"),
    ("---\nid: a\ntitle: T\n---\nText.", "missing"),
])
def test_bad_documents_are_rejected(text, message):
    with pytest.raises(CorpusError, match=message):
        parse_doc(text, "a.md", {"corp", "lit", "emp"})


def test_empty_docs_folder_is_an_error(tmp_path):
    with pytest.raises(CorpusError):
        build_corpus(tmp_path)


@pytest.mark.parametrize("role, doc, expected", [
    ("partner", {"group": "corp", "matter": "CORP-1104"}, True),
    ("partner", {"group": "corp", "matter": "CORP-1104", "class": "billing"}, True),
    ("partner", {"group": "lit", "matter": "LIT-2201"}, False),
    ("associate", {"group": "lit", "matter": "LIT-2201"}, True),
    ("associate", {"group": "lit", "matter": "LIT-2201", "class": "billing"}, False),
    ("associate", {"group": "firm"}, True),
    ("trainee", {"group": "emp", "matter": "EMP-3307"}, True),
    ("trainee", {"group": "emp", "matter": "EMP-3999"}, False),
    ("trainee", {"group": "firm"}, True),
    ("trainee", {"group": "firm", "class": "billing"}, False),
    ("partner", {"group": "firm", "class": "billing"}, True),
])
def test_access_rule(users, role, doc, expected):
    assert acl.allowed(users[role], doc) is expected


@pytest.mark.parametrize("question, ids", [
    ("What is the long-stop date in CORP-1104?", ["CORP-1104"]),
    ("status of corp 1104 please", ["CORP-1104"]),
    ("Larch long stop date", ["CORP-1104"]),
    ("When does Project Larch complete?", ["CORP-1104"]),
    ("What did Merrowdale Foods agree to pay?", ["CORP-1104"]),
    ("What does Calder Haulage plc owe?", ["LIT-2201"]),
    ("Compare Project Larch with the Brightwater Dental matter", ["CORP-1104", "EMP-3307"]),
    ("How many days of annual leave do staff get?", []),
    ("Is a larchwood fence a fixture?", []),
    ("What did Fenwick claim?", ["LIT-2201"]),
    ("the Calder matter", ["LIT-2201"]),
    ("What has Merrowdale agreed?", ["CORP-1104"]),
    ("What did Brightwater Dental offer?", ["EMP-3307"]),
])
def test_matter_detector(question, ids):
    assert [m["id"] for m in acl.detect_matters(question, MATTERS)] == ids


def test_aliases_cover_each_side_of_a_v_name_and_ampersand_clients():
    matter = {"id": "EMP-3307", "name": "Baskerville v Wren & Pike", "client": "Wren & Pike Bakeries Ltd"}
    aliases = acl.matter_aliases(matter)
    assert {"emp 3307", "emp3307", "baskerville", "wren pike", "wren pike bakeries", "baskerville v wren pike"} <= set(aliases)
    assert acl.detect_matters("What settlement authority has Wren & Pike given us?", [matter]) == [matter]
    assert acl.detect_matters("How should I wrench a pike?", [matter]) == []


@pytest.mark.parametrize("question, billing", [
    ("What is the work in progress on the Calder matter?", True),
    ("Calder WIP", True),
    ("How much recorded time is on the file?", True),
    ("What hourly rate does a partner charge?", True),
    ("What is my charge-out rate?", True),
    ("How much time can a partner write off?", True),
    ("How much does Vantry counterclaim for unpaid invoices?", False),
    ("How much security for costs should we seek?", False),
    ("What monthly fee will the consultant receive?", False),
    ("Who rebuilt the wall?", False),
])
def test_billing_terms(question, billing):
    assert acl.asks_about_billing(question) is billing


def test_billing_rule_only_binds_users_without_billing(users):
    question = "What is the fee cap?"
    assert acl.billing_denied(users["associate"], question) is True
    assert acl.billing_denied(users["trainee"], question) is True
    assert acl.billing_denied(users["partner"], question) is False
    assert acl.billing_denied(users["associate"], "When is disclosure due?") is False
    assert all(acl.class_denied(u, question, FIRM) is acl.billing_denied(u, question) for u in users.values())


def test_denied_matters_follow_the_user(users):
    question = "When is disclosure due in LIT-2201?"
    assert [m["id"] for m in acl.denied_matters(users["trainee"], question, MATTERS)] == ["LIT-2201"]
    assert acl.denied_matters(users["associate"], question, MATTERS) == []
    assert acl.denied_matters(users["trainee"], "Okafor tribunal claim hearing date", MATTERS) == []


def test_blocked_count_and_all_denied(users, corpus):
    docs = {d["id"]: d for d in corpus["docs"]}
    hits = [{"doc": "lit-2201-billing-note"}, {"doc": "lit-2201-billing-note"}, {"doc": "corp-1104-spa-draft"},
            {"doc": "lit-2201-case-note"}]
    assert acl.count_blocked(users["associate"], hits, docs) == 2
    assert acl.top_hits_all_denied(users["associate"], hits, docs) is True
    assert acl.top_hits_all_denied(users["associate"], hits[2:], docs) is False
    assert acl.top_hits_all_denied(users["associate"], [], docs) is False


def test_a_firm_wide_hit_near_the_top_stops_the_top_hits_refusal(users, corpus):
    docs = {d["id"]: d for d in corpus["docs"]}
    denied, firm = {"doc": "corp-1104-spa-draft"}, {"doc": "firm-holiday-policy"}
    assert acl.top_hits_all_denied(users["trainee"], [denied, denied, firm, denied], docs) is False
    assert acl.top_hits_all_denied(users["trainee"], [denied, denied, denied, firm], docs) is True


def test_code_fences_keep_their_lines_and_are_not_split():
    body = "Run it.\n```bash\nmake dev   # start\n\nmake test\n```\n\nNext   paragraph\nwraps."
    assert [p["text"] for p in split_paragraphs(body)] == [
        "Run it.\n```bash\nmake dev   # start\n\nmake test\n```", "Next paragraph wraps."]


# ---------- classes ----------

@pytest.mark.parametrize("user, doc, expected", [
    ({"groups": ["clin"], "classes": ["clinical"]}, {"group": "clin", "matter": "P", "class": "clinical"}, True),
    ({"groups": ["clin"], "classes": []}, {"group": "clin", "matter": "P", "class": "clinical"}, False),
    ({"groups": ["clin"]}, {"group": "clin", "matter": "P", "class": "clinical"}, False),
    ({"groups": [], "classes": ["clinical"]}, {"group": "clin", "matter": "P", "class": "clinical"}, False),
    ({"groups": [], "matters": ["P"], "classes": ["clinical"]}, {"group": "clin", "matter": "P", "class": "clinical"}, True),
    ({"groups": [], "classes": ["hr"]}, {"group": "firm", "class": "hr"}, True),
    ({"groups": [], "classes": ["board"]}, {"group": "firm", "class": "hr"}, False),
    ({"groups": ["corp"], "billing": True}, {"group": "corp", "matter": "M", "class": "billing"}, True),
    ({"groups": ["corp"], "classes": ["billing"]}, {"group": "corp", "matter": "M", "class": "billing"}, True),
    ({"groups": ["corp"], "billing": False, "classes": []}, {"group": "corp", "matter": "M", "class": "billing"}, False),
    ({"groups": ["corp"], "classes": []}, {"group": "corp", "matter": "M"}, True),
])
def test_class_rule(user, doc, expected):
    assert acl.allowed(user, doc) is expected


def test_billing_terms_only_apply_where_the_billing_class_is_used():
    software = {"users": [{"id": "dev", "groups": ["eng"], "classes": []}]}
    assert acl.class_terms(software) == {}
    assert acl.class_denied(software["users"][0], "How does billing-service prorate an invoice?", software) is False
    assert "billing" in acl.class_terms(FIRM)
    users = {u["id"]: u for u in FIRM["users"]}
    assert acl.class_denied(users["associate"], "What is the fee cap?", FIRM) is True
    assert acl.class_denied(users["partner"], "What is the fee cap?", FIRM) is False


def test_firm_json_can_add_class_terms_and_matter_aliases():
    firm = {"users": [{"id": "a", "classes": []}, {"id": "b", "classes": ["board"]}], "class_terms": {"board": ["Board pack"]}}
    assert acl.class_denied(firm["users"][0], "Show me the board pack for March", firm) is True
    assert acl.class_denied(firm["users"][1], "Show me the board pack for March", firm) is False
    matter = {"id": "REPO-BILL", "name": "billing-service", "group": "eng", "client": "", "aliases": ["Billing repo"]}
    assert "billing repo" in acl.matter_aliases(matter) and "billing service" in acl.matter_aliases(matter)


def test_a_matter_whose_documents_are_all_out_of_class_is_closed(health):
    firm, corpus, index, users = health
    record = next(m for m in firm["matters"] if m["id"] == "PAT-00412")
    assert acl.matter_open(users["nurse"], record, index.docs) is True
    assert acl.matter_open(users["admin"], record, index.docs) is False
    assert acl.matter_open(users["admin"], firm["matters"][0], index.docs) is True
    assert acl.matter_open(users["admin"], record) is True  # documents unknown: group rule only
