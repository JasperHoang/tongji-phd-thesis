import json
from pathlib import Path

import numpy as np
import pytest

from output_history import AcceptedOutputHistory


def test_numerical_rollback_preserves_both_branches_and_future_snapshot(tmp_path: Path):
    h = AcceptedOutputHistory(tmp_path)
    h.append({"time_s":2.,"volume_m3":2.})
    h.append({"time_s":4.,"volume_m3":4.})
    np.savez(tmp_path/"state_00004.000s.npz",time_s=4.,aperture_m=[.1,.2])
    (tmp_path/"state_00004.000s_front.csv").write_text("old front",encoding="utf-8")
    assert h.append({"time_s":3.,"volume_m3":3.})
    assert h.last_update_was_rollback
    assert [r["time_s"] for r in h.rows] == [2.,3.]
    archived = tmp_path/"rolled_back_states/event_001/state_00004.000s.npz"
    with np.load(archived) as d:
        np.testing.assert_array_equal(d["aperture_m"],[.1,.2])
    assert not (tmp_path/"state_00004.000s.npz").exists()
    assert h.rollback_events[0]["discarded_history_rows"] == [{"time_s":4.,"volume_m3":4.}]
    h.append({"time_s":4.,"volume_m3":4.1})
    journal = [json.loads(s) for s in (tmp_path/"accepted_output_journal.jsonl").read_text().splitlines()]
    assert [r["row"]["time_s"] for r in journal] == [2.,4.,3.,4.]
    assert [r["time_s"] for r in h.rows] == [2.,3.,4.]


def test_checkpoint_time_is_replaced_without_duplicate_current_branch(tmp_path: Path):
    h = AcceptedOutputHistory(tmp_path)
    for t in [2.,3.,4.]: h.append({"time_s":t,"volume_m3":t})
    h.append({"time_s":3.,"volume_m3":3.1})
    assert h.rows == [{"time_s":2.,"volume_m3":2.},{"time_s":3.,"volume_m3":3.1}]
    assert len(h.rollback_events[0]["discarded_history_rows"]) == 2
    assert not h.append({"time_s":3.,"volume_m3":3.1})
    assert h.report()["journal_output_count"] == 4


def test_positive_short_steps_are_retained_not_relative_isclose_filtered(tmp_path: Path):
    h = AcceptedOutputHistory(tmp_path)
    assert h.append({"time_s":300.})
    assert h.append({"time_s":300.000001})
    with pytest.raises(ValueError): h.append({"time_s":float("nan")})
