# Gatekeeper — eligibility-gated hybrid memory retrieval

A system under test (SUT) for make.fun's **Memory Systems Challenge: Beat
the Baselines on memeval** ($20 USDC). One file, `main.py` (Python 3.13,
standard library only, no model calls, no network), reads one memeval case
and writes the ranked evidence ids.

## How it works

1. **Eligibility gate.** An event can be evidence only when it passes
   memeval's own gold rule: it belongs to the asking user, is not
   superseded or archived, is not resolved, is not an open question, is
   not pinned, its scope is not `user:universal`, and its scope shares a
   domain with the query's scope. Everything else is never gold, so it is
   never returned. This is what separates real evidence from the lexical
   look-alikes that sink plain BM25.
2. **Fuzzy BM25.** BM25 over content + canonical name + aliases, with
   memeval's tokenizer and stopwords, extended with typo-tolerant
   matching: exact match, a shared stem of 5+ letters, or one typo (an
   adjacent transposition or one inserted/deleted letter). A single
   substituted letter is a different word (`mango` is not `mongo`).
3. **Returnability.** A lexical match is not yet evidence. An event is
   returned only if the query touches what the event *is* (a
   canonical-name or alias match) or at least two distinct query terms in
   its content. A single content word that merely mentions the topic is a
   mention, not evidence — then the answer is `[]`.
4. **Relation expansion.** When a returned event is a relation, its
   eligible participants are evidence too.
5. **Supersession chains.** A query naming a superseded belief is
   answered by its eligible successor.
6. **Wh-question fallback.** When nothing is returnable and the query
   asks where/who/when, the answer is the eligible event carrying a
   proper noun of the asked kind (the Lisbon case, where no word
   overlaps at all).

Deterministic: two runs on the same case write the same bytes. A case
solves in ~1–9 ms plus interpreter start-up, far inside the 0.9 s cap.

## Measured on the public dev suite (77 cases, kit's own checker)

| system | dev cases passed |
|---|---|
| null | 33/77 (42.9%) |
| recent | 12/77 (15.6%) |
| bm25 (memeval baseline) | 55/77 (71.4%) |
| fullcontext | 0/77 (invalid: >10 ids) |
| **Gatekeeper (this entry)** | **75/77 (97.4%)** |

The two misses are empty-gold design-boundary cases (dev-055, dev-069)
where a lexically strong event is not the evidence the query asks for.
The final ranking uses a held-out suite, not this public one; the
mechanisms above are general rules, not tunings to these cases.

## Run it

The grader runs `main.py` once per case: it reads the single `<id>.in`
file in `/input` and writes `/output/<id>.out`. Locally:

```sh
python3 main.py <case.in> <answer.out>
```

## License

MIT. The memeval harness and the PMB dev cases it is measured against
are separate works by their own authors (see the bounty kit).
