"""Step 9: the numbers check passes true figures and flags a planted wrong one."""
import numpy as np

from frl.check_numbers import check


def test_flags_only_the_number_not_in_results(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("PR-AUC 0.510, caught $68,804 (14.8%) at a 1% budget over 15 days; `make 123.4` and $99,999 lost.")
    bad = check(doc, np.array([0.5101, 68803.85, 0.1478]))
    assert len(bad) == 1 and "$99,999" in bad[0]       # settings (1%, 15) and code are skipped
