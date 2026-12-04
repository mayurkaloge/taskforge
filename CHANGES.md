# Changes

- Vacuous passes on absent paths (agents/evals/expect.py): a `count` expectation on a path the result lacks counted 0 and passed with `max: 0`, and `excludes` on an absent path passed because there were no items to check — a mistyped path silently certified an assistant. Absent paths now fail with "the result has no <path>"; paths that exist keep their exact prior meaning (empty lists still pass `max: 0` / `excludes`). Failing test first: `test_an_expectation_on_a_path_the_result_lacks_does_not_pass_vacuously` (tests/test_trust.py).
