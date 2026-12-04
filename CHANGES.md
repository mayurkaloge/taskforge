# Changes

One line per change, with the reason.

- `agents/ui/prometheus.py` (new): renders the runs table's figures as Prometheus text — run counts by status and job kind, run durations, cost, model requests, check retries, tool errors, and today's budget figures — because operations needs them from a scraper, not a browser.
- `agents/state.py`: `Store.ready()` — a trivial database query, so a readiness probe can report a real dependency rather than a constant 200.
- `agents/ui/server.py`: three new routes. `/healthz` (liveness, open — carries no data), `/readyz` (open — says only whether the database answers, never why), `/metrics` (behind sign-in like run history, bearer token for scrapers; labels carry platform enums only, no assistant, model, user or configuration names). No existing route changed.
- `tests/test_health_metrics.py` (new): covers the endpoints' behaviour and security posture — open liveness, readiness with an unreachable database that leaks nothing (not even the address), metrics refused to an unsigned caller, metrics served to a session and to a bearer token, no user content or secrets in the exposition.
