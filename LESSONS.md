# Lessons

- 2026-09-24: mutmut guessed source_paths from the cwd basename; a test that spawns a child Python inside mutants/ re-ran the guess there ("mutants"), crashed, and the nightly mutation job checked 0 mutants for 6 nights. `[tool.mutmut] source_paths` is now explicit. Caught by: the nightly gate's 0-checked check.
- 2026-12-08: `balance_report` indexed its inputs before the shape checks ran, which lived only in a function it called later; mismatched columns leaked as IndexError (#18). Each exported function now checks every array it indexes before its first index, and a ValueError regression test per shape. Caught by: nightly Hypothesis fuzz of the public API.
