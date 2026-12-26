"""Regression checks for occupied strips and explicit terminal qualification."""
import json
from pathlib import Path

import numpy as np
import pytest

from continuation_publication import KIND, MODE, qualify, sha
from sync_depth_figures import metrics, tail_records


def test_partial_cells_use_saved_occupancy_and_do_not_scale_width_twice():
    width = np.asarray([.001, .002, .003, .004])
    original = width.copy()
    state = {"nx": 2, "ny": 2, "hx_m": 1., "hy_m": 1., "x_m": np.asarray([-.5, .5, -.5, .5]),
             "depth_m": np.asarray([-.5, -.5, .5, .5]), "active": np.ones(4, dtype=bool),
             "fill_fraction": np.asarray([.45, .36, .60, .48]), "aperture_m": width,
             "fluid_pressure_pa": np.full(4, 4.e7), "net_pressure_pa": np.full(4, 4.e6),
             "front_segments_m": np.asarray([[-.75, -.6, .6, -.6], [.6, -.6, .6, .8],
                                              [.6, .8, -.75, .8], [-.75, .8, -.75, -.6]]), "time_s": 1.}
    info = {"seed_time_s": 0., "seed_volume_m3": .001, "leakoff_m3": .021}
    case = {"case_id": "test", "injection_depth_m": 2000., "status": "partial"}
    row = metrics(state, info, case, [])
    assert row["max_row_length_m"] == pytest.approx(1.08)
    assert row["max_column_height_m"] == pytest.approx(1.05)
    assert row["area_m2"] == pytest.approx(1.89)
    assert row["front_length_envelope_m"] == pytest.approx(1.35)
    assert row["front_height_envelope_m"] == pytest.approx(1.4)
    assert row["volume_m3"] == pytest.approx(.01)
    assert row["max_aperture_mm"] == 4.
    assert row["mass_relative_error"] < 1.e-14
    assert np.array_equal(width, original)


def test_partial_journal_line_is_not_adopted(tmp_path):
    path = tmp_path / "index.jsonl"
    path.write_bytes(b'{"time_s": 1}\n{"time_s": 2')
    assert tail_records(path) == [{"time_s": 1}]


def certificate_fixture(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "continuation_manifest.json").write_text(json.dumps({"mode": MODE}), encoding="utf-8")
    raw = run / "state.npz"
    raw.write_bytes(b"immutable-test-state")
    audit = run / "audit.json"
    audit.write_text(json.dumps({"passed": True, "require_terminal": True, "run": str(run), "errors": [],
                                "elapsed_from_original_seed_s": 120., "accepted_tail_steps_independently_checked": 1,
                                "minimum_raw_tail_pressure_pa": 1., "maximum_raw_step_mass_relative_error": 1.e-12}), encoding="utf-8")
    certificate = {"passed": True, "kind": KIND, "mode": MODE, "case_id": "z2001", "run": str(run),
                   "target_snapshot": str(raw), "elapsed_s": 120., "rate_m3_s": .03,
                   "independent_audit": str(audit), "display_bound_files_sha256": {str(raw): sha(raw), str(audit): sha(audit)}}
    path = run / "certificate.json"
    path.write_text(json.dumps(certificate), encoding="utf-8")
    return run, raw, path, certificate


def test_foreign_case_or_changed_raw_file_cannot_pass(tmp_path):
    run, raw, path, _ = certificate_fixture(tmp_path)
    entry = {"case_id": "z2001", "strict_continuation_certificate": "run/certificate.json"}
    assert qualify(tmp_path, entry, run, raw)["passed"]
    assert not qualify(tmp_path, {**entry, "case_id": "z2004"}, run, raw)["passed"]
    raw.write_bytes(b"changed")
    assert not qualify(tmp_path, entry, run, raw)["passed"]


def test_short_continuation_or_nonterminal_audit_cannot_pass(tmp_path):
    run, raw, path, certificate = certificate_fixture(tmp_path)
    entry = {"case_id": "z2001", "strict_continuation_certificate": "run/certificate.json"}
    certificate["elapsed_s"] = 90.1
    path.write_text(json.dumps(certificate), encoding="utf-8")
    assert not qualify(tmp_path, entry, run, raw)["passed"]
    certificate["elapsed_s"] = 120.
    Path(certificate["independent_audit"]).write_text(json.dumps({"passed": True, "require_terminal": False}), encoding="utf-8")
    certificate["display_bound_files_sha256"][certificate["independent_audit"]] = sha(Path(certificate["independent_audit"]))
    path.write_text(json.dumps(certificate), encoding="utf-8")
    assert not qualify(tmp_path, entry, run, raw)["passed"]


@pytest.mark.parametrize("damaged_exit", [False, True])
def test_one_rejected_terminal_does_not_block_another_case(tmp_path, monkeypatch, damaged_exit):
    import continuation_publication as publication
    (tmp_path / "verification").mkdir()
    cases = [{"case_id": c, "config": "old/config.json", "run_directory": "old/" + c} for c in ("z2001", "z2004")]
    publication.write(tmp_path / "campaign.json", {"metadata": {}, "cases": cases})
    publication.write(tmp_path / "summary.json", {"cases": [{"case_id": c["case_id"], "status": "partial"} for c in cases]})
    jobs = []
    for case in cases:
        run = tmp_path / case["case_id"]
        run.mkdir()
        publication.write(run / "execution.json", {"return_code": 0})
        if damaged_exit and case["case_id"] == "z2001":
            (run / "execution.json").write_bytes(b"\x00" * 345)
        publication.write(run / "continuation_manifest.json", {"mode": MODE})
        jobs.append({"case_id": case["case_id"], "output": str(run)})
    publication.write(tmp_path / "verification/strict_v17_launches.json", jobs)

    def controlled_audit(root, case, run):
        if case["case_id"] == "z2001":
            raise ValueError("failed mass check")
        path = run / "strict_publication_certificate.json"
        path.write_text("{}", encoding="utf-8")
        return path

    monkeypatch.setattr(publication, "certify", controlled_audit)
    assert publication.adopt_finished(tmp_path) == ["z2004"]
    assert publication.read(tmp_path / "z2001/publication_rejection.json")["passed"] is False
    if damaged_exit:
        assert (tmp_path / "z2001/execution.json").read_bytes() == b"\x00" * 345


def test_interrupted_job_requires_a_real_solver_and_preserves_corrupt_record(tmp_path):
    import os
    from sync_depth_figures import execution_state

    assert execution_state(tmp_path, set()) == "interrupted; no active solver"
    active = {os.path.normcase(str(tmp_path.resolve()))}
    assert execution_state(tmp_path, active) == "continuation"
    (tmp_path / "execution.json").write_bytes(b"\x00" * 345)
    assert execution_state(tmp_path, set()) == "interrupted; exit record unreadable"
    (tmp_path / "failure.json").write_text('{"error": "Simulation failed."}', encoding="utf-8")
    assert execution_state(tmp_path, set()) == "stopped before target"
    assert (tmp_path / "execution.json").read_bytes() == b"\x00" * 345


def test_globalized_protocol_requires_all_coupling_state_checks(tmp_path):
    run, raw, path, certificate = certificate_fixture(tmp_path)
    mode = "globalized_front_continuation_v18"
    certificate["mode"] = mode
    (run / "continuation_manifest.json").write_text(json.dumps({"mode": mode}), encoding="utf-8")
    path.write_text(json.dumps(certificate), encoding="utf-8")
    entry = {"case_id": "z2001", "strict_continuation_certificate": "run/certificate.json"}
    assert not qualify(tmp_path, entry, run, raw)["passed"]
    audit_path = Path(certificate["independent_audit"])
    audit = json.loads(audit_path.read_text("utf-8"))
    audit.update(native_base_checks_preserved=True, additional_coupling_states_checked=1)
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    certificate["display_bound_files_sha256"][str(audit_path)] = sha(audit_path)
    path.write_text(json.dumps(certificate), encoding="utf-8")
    assert qualify(tmp_path, entry, run, raw)["passed"]
    audit["additional_coupling_states_checked"] = 0
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    certificate["display_bound_files_sha256"][str(audit_path)] = sha(audit_path)
    path.write_text(json.dumps(certificate), encoding="utf-8")
    assert not qualify(tmp_path, entry, run, raw)["passed"]


def test_protocol_must_match_actual_manifest(tmp_path):
    run, raw, path, certificate = certificate_fixture(tmp_path)
    entry = {"case_id": "z2001", "strict_continuation_certificate": "run/certificate.json"}
    (run / "continuation_manifest.json").write_text(json.dumps({"mode": "different_protocol"}), encoding="utf-8")
    assert not qualify(tmp_path, entry, run, raw)["passed"]


@pytest.mark.parametrize('mode',['wet_area_face_direct_continuation_v24','wet_area_face_cycle_continuation_v26'])
def test_wet_continuation_requires_geometry_and_discretization_disclosure(tmp_path,mode):
    run, raw, path, certificate = certificate_fixture(tmp_path)
    certificate['mode'] = mode
    (run / 'continuation_manifest.json').write_text(json.dumps({'mode': mode}), encoding='utf-8')
    audit_path = Path(certificate['independent_audit'])
    report = json.loads(audit_path.read_text('utf-8'))
    report.update(native_base_checks_preserved=True, additional_coupling_states_checked=1,
                  wet_area_face_geometry_audit_passed=True)
    audit_path.write_text(json.dumps(report), encoding='utf-8')
    certificate['display_bound_files_sha256'][str(audit_path)] = sha(audit_path)
    entry = {'case_id': 'z2001', 'strict_continuation_certificate': 'run/certificate.json'}
    path.write_text(json.dumps(certificate), encoding='utf-8')
    assert not qualify(tmp_path, entry, run, raw)['passed']
    certificate['changed_spatial_discretization_disclosed'] = True
    path.write_text(json.dumps(certificate), encoding='utf-8')
    assert qualify(tmp_path, entry, run, raw)['passed']
    report['wet_area_face_geometry_audit_passed'] = False
    audit_path.write_text(json.dumps(report), encoding='utf-8')
    certificate['display_bound_files_sha256'][str(audit_path)] = sha(audit_path)
    path.write_text(json.dumps(certificate), encoding='utf-8')
    assert not qualify(tmp_path, entry, run, raw)['passed']


def test_terminal_metadata_restoration_only_adds_recorded_fields():
    from finalize_terminal_metadata import restore_summary
    summary={'seed_time_s':.34,'final':{'elapsed_from_seed_s':120.,'volume_m3':3.4}}
    original=json.loads(json.dumps(summary))
    provenance={'solver_commit':'a'*40}
    coordinates={'source_element':10}
    seed={'opening_unchanged':True}
    restored=restore_summary(summary,provenance,coordinates,seed)
    assert summary==original
    assert restored=={**original,'solver_commit':'a'*40,'coordinates':coordinates,'seed_checks':seed}
    with pytest.raises(ValueError):
        restore_summary({**summary,'solver_commit':'b'*40},provenance,coordinates,seed)


def test_postprocessing_record_is_separate_and_binds_unchanged_data(tmp_path):
    import continuation_publication as publication
    raw=tmp_path/'raw.npz';raw.write_bytes(b'unchanged numerical fields')
    record={'kind':'terminal_metadata_revalidation','passed':True,'return_code':0,
            'original_solver_successful_exit_claimed':False,'original_execution_record_created':False,
            'physical_arrays_modified':False,
            'summary_fields_added':['solver_commit','coordinates','seed_checks'],
            'run':str(tmp_path),'bound_files_sha256':{str(raw):sha(raw)}}
    path=tmp_path/'postprocessing_completion.json';publication.write(path,record)
    selected,result=publication.checked_completion(tmp_path)
    assert selected==path and result==record
    assert not (tmp_path/'execution.json').exists()
    record['original_solver_successful_exit_claimed']=True;publication.write(path,record)
    with pytest.raises(AssertionError):publication.checked_completion(tmp_path)
    record['original_solver_successful_exit_claimed']=False;publication.write(path,record)
    raw.write_bytes(b'changed fields')
    with pytest.raises(AssertionError):publication.checked_completion(tmp_path)


def test_original_execution_record_cannot_be_overridden(tmp_path):
    import continuation_publication as publication
    publication.write(tmp_path/'execution.json',{'return_code':1})
    publication.write(tmp_path/'postprocessing_completion.json',{'return_code':0})
    selected,record=publication.checked_completion(tmp_path)
    assert selected==tmp_path/'execution.json' and record['return_code']==1


def test_terminal_certificate_binds_renderer_export_only_when_all_fields_equal(tmp_path):
    import numpy as np
    from continuation_publication import terminal_publication_snapshot
    folder=tmp_path/'results';folder.mkdir()
    scheduled=folder/'state_00120.000s.npz'
    fields={'time_s':np.array(120.),'width':np.array([.01,.02]),'label':np.array('frozen')}
    np.savez(scheduled,**fields)
    assert terminal_publication_snapshot(tmp_path,120.)==scheduled
    last=folder/'last_accepted_state.npz';np.savez(last,**fields)
    assert terminal_publication_snapshot(tmp_path,120.)==last
    np.savez(last,**{**fields,'width':np.array([.01,.03])})
    with pytest.raises(AssertionError):terminal_publication_snapshot(tmp_path,120.)
