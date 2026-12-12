"""The README's quoted refusals and printed output are what the code produces.

The README quotes two refusal messages and one `format_battery` line, each from
the same fixtures this suite uses, and tells the reader how to opt out of the
vacuous-control refusal. None of it was executed by anything: the 0.4.0 balance
check made "pass require_selective_match=False" raise on the README's own GC
example, and the caliper example's interval never matched the code that shipped
with it. These tests run each quoted example and compare against the README
text itself, so the prose cannot drift from the code without a red test.

README.md has to be in mutmut's copy of the tree for this file to run there;
`[tool.mutmut] also_copy` in pyproject.toml puts it there.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from test_balance import confounded_frame
from test_battery import _frame

from confound_controls import bootstrap_auroc, evaluate_confound, format_battery

README = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")


def _blocks(text):
    """Every fenced code block's body, in order."""
    return re.findall(r"^```[^\n]*\n(.*?)^```", text, flags=re.MULTILINE | re.DOTALL)


def _flat(text):
    return " ".join(text.split())


def _vacuous_case():
    df, probs = _frame(n_pos=150, n_neg=150, confound_drives=True)
    anchor = bootstrap_auroc(df["label"], [probs[i] for i in df["id"]]).point
    return df, probs, anchor


def _refusal(df, probs, anchor):
    with pytest.raises(ValueError) as exc:
        evaluate_confound(df, probs, ["gc"], anchor, name="gc")
    return str(exc.value)


def test_every_refusal_the_readme_quotes_is_the_one_raised():
    quoted = [b for b in _blocks(README) if b.startswith("ValueError: ")]
    # Two are quoted; finding none would make the loop below pass vacuously.
    assert len(quoted) == 2, quoted
    actual = {
        "150 matched from 150": _refusal(*_vacuous_case()),
        "did not balance 'gc'": _refusal(*confounded_frame()),
    }
    for block in quoted:
        (key,) = [k for k in actual if k in _flat(block)]
        want = _flat(block.removeprefix("ValueError: "))
        assert _flat(actual[key]).startswith(want), (want, actual[key])


def test_the_readme_opt_out_from_the_vacuous_refusal_works_on_its_own_example():
    df, probs, anchor = _vacuous_case()
    # The selectivity opt-out alone is refused by the balance check on this
    # example, so the README has to name max_smd=None in the same paragraph.
    with pytest.raises(ValueError, match=r"did not balance 'gc'"):
        evaluate_confound(df, probs, ["gc"], anchor, name="gc", require_selective_match=False)
    (para,) = [p for p in README.split("\n\n") if "require_selective_match=False` if you mean" in p]
    assert "`max_smd=None`" in para, para
    # Positive control: with both, the result exists and is flagged as the README says.
    res = evaluate_confound(
        df, probs, ["gc"], anchor, name="gc", require_selective_match=False, max_smd=None
    )
    assert res.match_selective is False
    assert "[VACUOUS CONTROL" in format_battery({"gc": res}, anchor)


def test_the_readme_caliper_output_is_what_format_battery_prints():
    df, prob, anchor = confounded_frame()
    res = evaluate_confound(df, prob, ["gc"], anchor, name="gc", caliper=0.1)
    printed = format_battery({"gc": res}, anchor).splitlines()
    (block,) = [b for b in _blocks(README) if "AUROC=0.5015" in b]
    assert block.rstrip("\n") in printed, (block, printed)
    b = res.balance
    claim = (
        f"|SMD| {abs(b.smd_before[0]):.3f} before matching, {abs(b.smd_after[0]):.3f} "
        f"after, and a variance ratio of {b.variance_ratio_after[0]:.3f}"
    )
    assert claim in _flat(README), claim
