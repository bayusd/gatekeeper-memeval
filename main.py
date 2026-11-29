#!/usr/bin/env python3
"""Gatekeeper: eligibility-gated hybrid memory retrieval for memeval.

A system under test for make.fun's Memory Systems Challenge. It reads one
memeval case ({"events": [...], "request": {...}}) and writes the ranked
evidence ids (or []) as a JSON array.

Method (all local, standard library only, no model calls, no network):

1. ELIGIBILITY GATE. An event can be evidence only when it passes memeval's
   own gold rule, stated in the bounty rules: it belongs to the asking user,
   is not superseded or archived, is not resolved, is not an open question,
   is not pinned, its scope is not user:universal, and its scope shares a
   domain with the query's scope (an event with no scope is in every scope).
   Everything else is never gold, so it is never returned. This alone is what
   separates real evidence from the lexical look-alikes that sink plain BM25
   (superseded decisions, pinned facts, other users' beliefs, out-of-scope
   beliefs, open questions).

2. FUZZY BM25. BM25 over each event's content + canonical name + aliases,
   with memeval's own tokenizer and stopwords, extended with typo-tolerant
   token matching: a query token matches a document token on an exact match,
   a shared stem of 5+ letters, or a single typo (an adjacent transposition
   or one inserted/deleted letter). A single substituted letter is NOT a
   typo: it is a different word (mango is not mongo). Short stems do not
   match by prefix (over is not overview, auth is not authentication).

3. RETURNABILITY. A lexical match is not yet evidence. An event is returned
   only if the query touches what the event IS (a canonical-name or alias
   match, a full multi-word alias covered) or at least two distinct query
   terms in its content. A single content word that merely mentions the
   topic (a character's name, the word "chapter", the word "open") is a
   mention, not evidence, and an empty answer is returned instead.

4. RELATION EXPANSION. When a returned event is a relation, its eligible
   participants are evidence too (a query about "auth service dependencies
   and failure modes" is answered by the dependency relation and by the
   Redis belief it points at, even though the belief shares no words with
   the query).

5. SUPERSESSION CHAINS. When the query names a superseded belief, its
   eligible successor is returned instead: the successor is the current
   belief, the superseded one is history.

6. WH-QUESTION FALLBACK. When nothing is returnable at all and the query
   asks where/who/when, the answer is the eligible event carrying a proper
   noun of the asked kind (a city for "which city", a name for "who", a
   date for "when") -- the Lisbon case, where no word overlaps at all.

Deterministic: ties break by coverage, then recency, then event id, so two
runs on the same case write the same bytes. One case runs in well under
0.1 s: pure Python, no imports beyond the standard library.

Usage (as the grader runs it): reads the single <id>.in file in /input and
writes /output/<id>.out. For local runs: main.py [input.json [output.json]]
"""

import json
import math
import os
import re
import sys
from collections import Counter
from functools import lru_cache

# --- memeval's tokenizer: same stopwords, same token pattern -------------
STOPWORDS = set(
    "a an the is are was were be been to of for from in on at and or as by "
    "with my me i we our you your it this that these those how what why "
    "when where should would can could do does did about any all so use "
    "using us its into has have had tell give please".split()
)
TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]")
MONTHS = set(
    "january february march april may june july august september october "
    "november december jan feb mar apr jun jul aug sep sept oct nov dec".split()
)
WEEKDAYS = set(
    "monday tuesday wednesday thursday friday saturday sunday mon tue wed "
    "thu fri sat sun".split()
)
PROPER_RE = re.compile(r"[A-Z][a-z]+(?:\s[A-Z][a-z]+)*")


def tokens(text):
    """Lowercase tokens with memeval's stopwords removed."""
    text = text.replace("İ", "i\u0307")
    return [w for w in TOKEN_RE.findall(text.lower()) if w not in STOPWORDS]


# --- typo-tolerant token matching ----------------------------------------
def _typo1(a, b):
    """One typo: an adjacent transposition, or one inserted/deleted letter.

    A single substituted letter is not a typo: it is a different word.
    """
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            return a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]
        return False
    if la > lb:
        a, b = b, a
    i = j = 0
    diff = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            j += 1
            diff += 1
            if diff > 1:
                return False
    return True


@lru_cache(maxsize=None)
def _match_kind(q, d):
    """0 = no match, 1 = exact, 2 = shared stem, 3 = one typo.

    Cached: the same (query token, document token) pairs are tested many
    times per case, and the vocabulary of a case is small.
    """
    if q == d:
        return 1
    lq, ld = len(q), len(d)
    if min(lq, ld) >= 5 and (d.startswith(q) or q.startswith(d)):
        return 2
    if lq >= 4 and ld >= 4 and abs(lq - ld) <= 1 and _typo1(q, d):
        return 3
    return 0


def fuzzy_match(q, d):
    """Does query token q match document token d?"""
    return _match_kind(q, d) > 0


def match_quality(q, d):
    kind = _match_kind(q, d)
    if kind == 1:
        return 1.0
    if kind == 2:
        return 0.9
    return 0.8


# --- eligibility: memeval's gold rule ------------------------------------
def eligible(event, request):
    """True when the event can be evidence for this query at all."""
    attrs = event.get("attributes") or {}
    if event.get("owner") != request.get("user"):
        return False
    if attrs.get("epistemic_status") in ("superseded", "archived"):
        return False
    if attrs.get("superseded_by"):
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("type") == "open_question":
        return False
    if attrs.get("pinned"):
        return False
    scopes = attrs.get("scope")
    if scopes and "user:universal" in scopes:
        return False
    qscopes = request.get("scope") or []
    if scopes and qscopes and not set(scopes) & set(qscopes):
        return False
    return True


def scope_ok(event, request):
    """Owner + scope-domain check (for superseded predecessors)."""
    attrs = event.get("attributes") or {}
    if event.get("owner") != request.get("user"):
        return False
    scopes = attrs.get("scope")
    if scopes and "user:universal" in scopes:
        return False
    qscopes = request.get("scope") or []
    if scopes and qscopes and not set(scopes) & set(qscopes):
        return False
    return True


# --- per-event token views ------------------------------------------------
def event_view(event):
    attrs = event.get("attributes") or {}
    canon = tokens((attrs.get("canonical_name") or "").replace("_", " "))
    aliases = [tokens(a) for a in (attrs.get("aliases") or [])]
    content = tokens(event.get("content") or "")
    doc = content + canon + [t for al in aliases for t in al]
    return {"event": event, "canon": canon, "aliases": aliases,
            "content": content, "doc": doc, "docset": set(doc)}


def alias_covered(alias_tokens, qset):
    """A multi-word alias matches only when every word is covered."""
    if not alias_tokens:
        return False
    return all(any(fuzzy_match(q, t) for q in qset) for t in alias_tokens)


# --- the retrieval --------------------------------------------------------
def solve(case):
    events = case.get("events") or []
    request = case.get("request") or {}
    query = request.get("query") or ""
    top_k = (request.get("budget") or {}).get("top_k") or 10
    if not query.strip():
        return []
    qset = sorted(set(tokens(query)))
    if not qset:
        return []

    elig = [e for e in events if eligible(e, request)]
    if not elig:
        return []
    by_id = {e["id"]: e for e in events if isinstance(e.get("id"), str)}
    views = [event_view(e) for e in elig]

    # Fuzzy BM25 over content + canonical name + aliases.
    docs = [v["doc"] for v in views]
    counts = [Counter(d) for d in docs]
    length = sum(len(d) for d in docs)
    avg = (length / len(docs)) if docs else 1.0
    if avg == 0:
        avg = 1.0
    n = float(len(docs))
    # For each query token: the document frequency under fuzzy matching,
    # and each document's matched tokens, term frequency and best quality.
    term_info = {}
    for q in qset:
        dfq = 0
        per_doc = []
        for j, v in enumerate(views):
            matched = [d for d in v["docset"] if fuzzy_match(q, d)]
            if matched:
                dfq += 1
                tf = sum(counts[j][d] for d in matched)
                qual = max(match_quality(q, d) for d in matched)
                per_doc.append((j, tf, qual))
        term_info[q] = (dfq, per_doc)

    scores = [0.0] * len(views)
    for q in qset:
        dfq, per_doc = term_info[q]
        idf = math.log(1.0 + (n - dfq + 0.5) / (dfq + 0.5))
        for j, tf, qual in per_doc:
            scores[j] += qual * idf * tf * 2.5 / (
                tf + 1.5 * (0.25 + 0.75 * len(docs[j]) / avg))

    ranked = []
    for i, v in enumerate(views):
        event = v["event"]
        anchor = any(any(fuzzy_match(q, t) for q in qset)
                     for t in v["canon"])
        if not anchor:
            for al in v["aliases"]:
                if alias_covered(al, qset):
                    anchor = True
                    break
        covered = {q for q in qset
                   if any(fuzzy_match(q, t) for t in v["content"])}
        ranked.append({
            "event": event, "score": scores[i], "anchor": anchor,
            "covered": len(covered),
            "returnable": anchor or len(covered) >= 2,
            "seq": event.get("sequence", 0),
        })

    order = sorted((r for r in ranked if r["returnable"]),
                   key=lambda r: (-r["score"], -r["covered"], -r["seq"],
                                  r["event"]["id"]))
    out = []
    seen = set()
    for r in order:
        out.append(r["event"]["id"])
        seen.add(r["event"]["id"])

    # Relation expansion: eligible participants of a returned relation.
    extra = []
    for r in order:
        attrs = r["event"].get("attributes") or {}
        if attrs.get("type") != "relation":
            continue
        for pid in (attrs.get("participants") or []):
            p = by_id.get(pid)
            if p is not None and eligible(p, request) and pid not in seen:
                extra.append(pid)
                seen.add(pid)

    # Supersession chains: a query naming a superseded belief is answered
    # by its eligible successor.
    succ = {}
    for e in events:
        attrs = e.get("attributes") or {}
        sb = attrs.get("superseded_by")
        if not sb or not scope_ok(e, request):
            continue
        view = event_view(e)
        anchor = any(any(fuzzy_match(q, t) for q in qset)
                     for t in view["canon"])
        if not anchor:
            for al in view["aliases"]:
                if alias_covered(al, qset):
                    anchor = True
                    break
        if not anchor:
            continue
        targets = sb if isinstance(sb, list) else [sb]
        for t in targets:
            cur = t
            walked = {cur}
            while True:
                nxt = by_id.get(cur)
                if nxt is None:
                    break
                na = nxt.get("attributes") or {}
                nsb = na.get("superseded_by")
                if not nsb:
                    break
                ns = nsb if isinstance(nsb, list) else [nsb]
                if ns[0] in walked:
                    break
                walked.add(ns[0])
                cur = ns[0]
            tgt = by_id.get(cur)
            if tgt is not None and eligible(tgt, request):
                strength = sum(
                    1 for q in qset
                    if any(fuzzy_match(q, t) for t in view["docset"]))
                if strength > succ.get(cur, 0):
                    succ[cur] = strength
    for pid in sorted(succ, key=lambda p: (-succ[p], p)):
        if pid not in seen:
            extra.append(pid)
            seen.add(pid)

    out = (out + extra)[:top_k]

    # Wh-question fallback: nothing returnable at all, and the query asks
    # for a place, a person or a time. Answer with the eligible event
    # carrying a proper noun of the asked kind.
    if not out:
        qlow = query.strip().lower()
        if re.search(r"\bwhich city\b|\bwhat city\b|\bwhere\b", qlow):
            mode = "place"
        elif re.search(r"\bwho\b", qlow):
            mode = "person"
        elif re.search(r"\bwhen\b|\bwhat date\b|\bwhat day\b", qlow):
            mode = "time"
        else:
            mode = None
        if mode:
            best = None
            for v in views:
                text = v["event"].get("content") or ""
                words = PROPER_RE.findall(text)
                first = text.split(None, 1)[0].strip("\"'(").rstrip(".,;:") \
                    if text.split() else ""
                good = []
                for w in words:
                    head = w.split()[0]
                    if head == first:
                        continue
                    wl = w.lower()
                    if mode == "place" and (wl in MONTHS or wl in WEEKDAYS):
                        continue
                    if mode == "time" and wl not in MONTHS \
                            and wl not in WEEKDAYS:
                        continue
                    good.append(w)
                if good:
                    key = (len(good), v["event"].get("sequence", 0))
                    if best is None or key > best[0]:
                        best = (key, v["event"]["id"])
            if best is not None:
                out = [best[1]]

    return out


# --- file in / file out ---------------------------------------------------
def _case_dirs():
    """Where the case file lives and where the answer goes.

    The grading sandbox mounts them at /input and /output. The kit's
    process driver (grade-local --driver process) instead stages each case
    in a temp dir and names it in MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.
    Prefer the environment dirs when they hold a case; fall back to the
    mounts.
    """
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    if not names and in_dir != "/input":
        try:
            names = sorted(f for f in os.listdir("/input")
                           if f.endswith(".in"))
        except OSError:
            names = []
        if names:
            in_dir = "/input"
    if not names:
        raise SystemExit("no .in file in the input dir")
    return in_dir, out_dir, names[0]


def main(argv):
    out_dir_default = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 2:
        in_path = argv[1]
        out_path = None
    else:
        in_dir, out_dir, name = _case_dirs()
        in_path = os.path.join(in_dir, name)
        out_path = None
        out_dir_default = out_dir
    with open(in_path, "r", encoding="utf-8") as f:
        case = json.load(f)
    result = solve(case)
    if out_path is None:
        case_id = os.path.basename(in_path)
        if case_id.endswith(".in"):
            case_id = case_id[:-3]
        out_path = os.path.join(out_dir_default, case_id + ".out")
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
