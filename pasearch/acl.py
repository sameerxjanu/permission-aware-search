"""Access rule, matter detector and refusal rules (see README.md, "How access works").

allowed(user, doc): doc.group == "firm" OR doc.group in user.groups OR
doc.matter in user.matters; and a doc with a class (billing, board, clinical, security, hr, ...)
also needs that class in user.classes. `billing: true` counts as the class "billing".
"""
from __future__ import annotations

import re

REFUSAL_TEXT = "You don't have access to that matter."  # default; firm.json may set its own


def refusal_text(firm: dict) -> str:
    """firm.json access_rules.refusal (or the older key refusal_text), else the default."""
    rules = firm.get("access_rules") or {}
    return rules.get("refusal") or rules.get("refusal_text") or REFUSAL_TEXT
# Refuse when every one of the best REFUSE_TOP_N unfiltered hits is denied, unless a firm-wide
# paragraph the user may open also ranks in the best FIRM_WIDE_WINDOW hits (then the question
# is probably about firm policy and the denied hits are noise).
REFUSE_TOP_N = 2
FIRM_WIDE_WINDOW = 3
# "blocked" counts distinct denied documents among the best BLOCKED_WINDOW unfiltered hits.
BLOCKED_WINDOW = 12

_COMPANY_SUFFIX = re.compile(
    r"\s+(ltd|limited|plc|llp|llc|inc|group|holdings|co|company|gmbh|sa|bv)\.?$", re.I
)
_MIN_ALIAS = 4
# Words that open a matter name but do not name the matter on their own.
_GENERIC_LEAD = frozenset({"project", "the", "re", "matter"})
# Client values that name nobody, and titles that mark a client as a person.
_NO_CLIENT = frozenset({"", "internal", "none", "n a"})
_HONORIFIC = re.compile(r"^(mr|mrs|ms|miss|mx|dr|prof|sir|dame)\.?\s+", re.I)
_CODE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\d[A-Za-z0-9-]*")   # FH-PT-00412
_LONG_NUMBER = re.compile(r"\d{5,}")                                   # 00412
# Phrases that mean the question is about billing (matched on whole words, after normalising).
BILLING_TERMS = (
    "billing", "billed", "unbilled", "bill", "wip", "work in progress", "recorded time", "time recorded",
    "fee cap", "fee estimate", "fixed fee", "hourly rate", "hourly rates", "charge out rate",
    "charge out rates", "write off", "written off", "money on account", "costs position",
)


def user_classes(user: dict) -> set:
    classes = set(user.get("classes") or [])
    if user.get("billing", False):  # v1 law data
        classes.add("billing")
    return classes


def allowed(user: dict, doc: dict) -> bool:
    in_scope = (
        doc.get("group") == "firm"
        or doc.get("group") in user.get("groups", [])
        or (doc.get("matter") is not None and doc.get("matter") in user.get("matters", []))
    )
    if not in_scope:
        return False
    return not doc.get("class") or doc["class"] in user_classes(user)


def can_access_matter(user: dict, matter: dict) -> bool:
    return matter.get("group") in user.get("groups", []) or matter.get("id") in user.get("matters", [])


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def matter_aliases(matter: dict) -> list[str]:
    """Normalised phrases that name a matter (or account, patient record, repository, site)."""
    aliases = set()
    matter_id = matter["id"]
    aliases.add(_norm(matter_id))                 # "corp 1104" (also matches CORP-1104)
    aliases.add(_norm(matter_id).replace(" ", ""))  # "corp1104"
    name = matter.get("name", "")
    if name:
        aliases.add(_norm(name))
        for side in re.split(r"\s+v\.?\s+", name):  # "Calderbrook", "Vantry", "Wren & Pike"
            aliases.add(_norm(side))
        words = _norm(name).split()
        if words and words[0] in _GENERIC_LEAD:
            aliases.add(" ".join(words[1:]))      # "larch" for "Project Larch"
        aliases.update(_norm(code) for code in _CODE.findall(name))            # "fh pt 00412"
    aliases.update(_LONG_NUMBER.findall(f"{matter_id} {name}"))                # "00412"
    client = re.sub(r"\([^)]*\)", "", matter.get("client") or "").strip()     # drop "(fictional)"
    if _norm(client) not in _NO_CLIENT:
        aliases.add(_norm(client))
        if _HONORIFIC.match(client):              # a person: full name and surname
            person = _norm(_HONORIFIC.sub("", client)).split()
            aliases.add(" ".join(person))
            aliases.add(person[-1])
        else:                                     # an organisation
            stripped = client
            while _COMPANY_SUFFIX.search(stripped):
                stripped = _COMPANY_SUFFIX.sub("", stripped)
            aliases.add(_norm(stripped))
            words = _norm(client).split()
            aliases.add(words[0])                 # "larchmere", "calderbrook"
            aliases.add(" ".join(words[:2]))      # "wren pike", "osprey quay"
    aliases.update(_norm(extra) for extra in matter.get("aliases", []))  # optional, from firm.json
    return sorted(a for a in aliases if len(a) >= _MIN_ALIAS)


def detect_matters(question: str, matters: list[dict]) -> list[dict]:
    """Matters the question names by id, project name or client (whole words)."""
    padded = f" {_norm(question)} "
    return [m for m in matters if any(f" {alias} " in padded for alias in matter_aliases(m))]


def matter_open(user: dict, matter: dict, docs_by_id: dict | None = None) -> bool:
    """Open when the user may open at least one of its documents. So a patient record whose
    every note is clinical-only is closed to a user without the clinical class, and a site is
    open to a buyer who may read its commercial contracts. With no documents known, the
    group and matter lists decide."""
    own = [d for d in (docs_by_id or {}).values() if d.get("matter") == matter["id"]]
    if not own:
        return can_access_matter(user, matter)
    return any(allowed(user, d) for d in own)


def denied_matters(user: dict, question: str, matters: list[dict], docs_by_id: dict | None = None) -> list[dict]:
    return [m for m in detect_matters(question, matters) if not matter_open(user, m, docs_by_id)]


def asks_about_billing(question: str) -> bool:
    padded = f" {_norm(question)} "
    return any(f" {term} " in padded for term in BILLING_TERMS)


def class_terms(firm: dict) -> dict:
    """Class -> phrases that mean a question is about that class of document.

    The billing list applies only where the organisation uses the billing class (some user
    holds it), so "billing-service" in a software company is not caught. firm.json may add
    or replace lists with an optional "class_terms": {"<class>": ["phrase", ...]}.
    """
    terms = {}
    if any("billing" in user_classes(u) or "billing" in u for u in firm.get("users", [])):
        terms["billing"] = BILLING_TERMS
    terms.update({k: tuple(_norm(t) for t in v) for k, v in (firm.get("class_terms") or {}).items()})
    return terms


def class_denied(user: dict, question: str, firm: dict) -> bool:
    """Class rule: refuse a question that uses a term of a class the user does not hold.
    (Classed documents never reach that user's sources in any case.)"""
    padded = f" {_norm(question)} "
    held = user_classes(user)
    return any(
        klass not in held and any(f" {term} " in padded for term in terms)
        for klass, terms in class_terms(firm).items()
    )


def billing_denied(user: dict, question: str) -> bool:
    """v1 name of the class rule for billing; kept for callers that have no firm at hand."""
    return "billing" not in user_classes(user) and asks_about_billing(question)


def blocked_docs(user: dict, hits: list[dict], docs_by_id: dict) -> list[str]:
    """Ids of the distinct denied documents among the best unfiltered hits, best first."""
    ids: list[str] = []
    for hit in hits[:BLOCKED_WINDOW]:
        if hit["doc"] not in ids and not allowed(user, docs_by_id[hit["doc"]]):
            ids.append(hit["doc"])
    return ids


def count_blocked(user: dict, hits: list[dict], docs_by_id: dict) -> int:
    """Distinct denied documents among the best unfiltered hits."""
    return len({h["doc"] for h in hits[:BLOCKED_WINDOW] if not allowed(user, docs_by_id[h["doc"]])})


def withheld_dominates(user: dict, hits: list[dict], docs_by_id: dict, window: int = 6) -> bool:
    """The best unfiltered hit, 2 of the best 3, or most of the best `window` hits are documents the user may
    not open. Used only after the model found no answer in the allowed sources: the honest
    reply is then a refusal, not "the documents do not say"."""
    denied = [not allowed(user, docs_by_id[h["doc"]]) for h in hits[:window]]
    return bool(denied) and (denied[0] or sum(denied[:3]) >= 2 or sum(denied) * 2 > len(denied))


def top_hits_all_denied(user: dict, hits: list[dict], docs_by_id: dict) -> bool:
    top = hits[:REFUSE_TOP_N]
    if not top or any(allowed(user, docs_by_id[h["doc"]]) for h in top):
        return False
    firm_wide_in_reach = any(
        docs_by_id[h["doc"]].get("group") == "firm" and allowed(user, docs_by_id[h["doc"]])
        for h in hits[:FIRM_WIDE_WINDOW]
    )
    return not firm_wide_in_reach
