# Roadmap

## C1 — done (v0.1.0)

Skeleton + 6 cases + 8 scorers + CLI + 24 tests + GitHub Actions smoke. Verified: deterministic 6/6, flaky 1/6, CI gate exit 0/1.

## C2 — done (v0.2.0)

Paired bootstrap regression + 30 cases + LLM judge + finscope adapter + Markdown report. Verified: baseline 30/30, flaky 5/30, comparison shows 5 regressed scorers with 95% CI, `--fail-on-regression` triggers exit 1.

## C3 — next: CI gate as a GitHub Action + multimodal-shopping adapter

- GitHub Actions workflow that runs `agentqa run` on every commit, posts the Markdown comparison as a PR comment via `gh pr comment`
- JUnit XML output (`--output-junit`) for native Actions test reporting
- 50+ cases (add 1 more failure mode: `multi_hop_rag` with citation traceability scoring)
- Third adapter: `multimodal-shopping-agent` HTTP client
- Full README/STATE/ROADMAP update; v0.3.0 release notes

## Future (after C3, no fixed target)

- Web UI for browsing past runs (only if a real target role needs the visual artefact)
- Vector recall evaluation (skip — covered by separate ablations in multimodal-shopping-agent)
- Distributed run execution (skip — 30 cases run in <1s)
- PyPI release (skip until asked)
- Long-context behaviour (cases >100k tokens, latency/cost tail-tracking)
- Adapter auto-discovery from a `pyproject.toml` `[project.entry-points."agentqa.adapters"]` group
- HTML diff report for PR comment rendering (only if Markdown stops being enough)