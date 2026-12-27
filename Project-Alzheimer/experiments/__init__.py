"""Measurements for the project report.

Spec §9 lists figures that "must be measured and reported, with no pass/fail
threshold -- these are the results section of the report, not assertions", and
spec §11 requires them to be "recorded somewhere durable".

Each module here exposes ``run()`` returning a plain dict of numbers.
``run_all.py`` executes them and writes ``results/`` as JSON plus a Markdown
summary that can be pasted into the report.

These are deliberately separate from ``tests/``. A test asserts a property
holds; an experiment reports a number without judging it. Mixing the two
produces tests that fail when a measurement moves, and measurements that get
quietly tuned until the tests pass.
"""
