"""Conservative, one-way proppant replay on accepted 0--120 s PL3D history.

Fluid face rates come from the actual EHL assembly. No balancing sink is added.
The inherited analytical transport closures are approximations, not the full
Dontsov--Peirce constitutive tables. Solids cannot leave through Carter leakoff.
The fluid source cell is also the particle source. If injection cannot fit, stop
adding sand and continue the declared carrier-fluid schedule; record this event.
If contraction overfills a cell, attempt explicit conservative one-hop local
rearrangement; no mechanical feedback or hydraulic opening change is implied.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import io
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import numpy as np
from scipy.sparse import csr_matrix, triu
from proppant_closures import PHI_M, ProppantSpec, blocking_function, qp_hat, settling_velocity
from verify_hydraulic import verify
from atomic_reports import atomic_json, atomic_csv
from local_capacity_repair import METHOD, over_capacity, make_frame, repair, RepairLog


def schedule_integral(t0: float, t1: float, end=120., phi=.06) -> float:
    """Exact integral of the inherited pad/ramp/constant volume concentration."""
    a, b = .25*end, .625*end
    value = 0.
    left, right = max(t0, a), min(t1, b)
    if right > left:
        value += phi*(.15*(right-left)+.85/(2*(b-a))*((right-a)**2-(left-a)**2))
    value += phi*max(t1-max(t0, b), 0.)
    return value


def hydraulic_edges(a):
    ids = a["ids"]
    F = csr_matrix((a["F_data"], a["F_indices"], a["F_indptr"]), shape=tuple(a["F_shape"]))
    if np.any(F[:, len(ids):].data):
        raise ValueError("Unexpected nonzero exterior flux column")
    upper = triu(F[:, :len(ids)], 1, format="coo")
    if np.any(upper.data < 0):
        raise ValueError("EHL off-diagonal transmissibility is negative")
    i, j = ids[upper.row], ids[upper.col]
    area = float(a["hx_m"]*a["hy_m"])
    q = area*upper.data*(a["pressure_pa"][i]-a["pressure_pa"][j])
    vertical = np.abs(a["depth_m"][j]-a["depth_m"][i]) > 1e-8
    return i, j, q, vertical


def conservative_transfer(solid, volume_next, upstream, downstream, amount, source):
    """Pairwise limiting: preserve every transferred grain and never clip mass."""
    n = len(solid)
    outgoing = np.bincount(upstream, weights=amount, minlength=n)
    donor_factor = np.minimum(1., np.divide(solid, outgoing, out=np.ones(n), where=outgoing>0))
    amount = amount*donor_factor[upstream]
    # Conservative receiving bound. Available space is evaluated before this
    # step's outflow, which is restrictive but vanishes as substeps refine.
    capacity = PHI_M*volume_next
    incoming = np.bincount(downstream, weights=amount, minlength=n)
    space = np.maximum(capacity-solid, 0.)
    receiver_factor = np.minimum(1., np.divide(space, incoming, out=np.ones(n), where=incoming>0))
    amount = amount*receiver_factor[downstream]
    updated = solid + np.bincount(downstream, weights=amount, minlength=n)-np.bincount(upstream, weights=amount, minlength=n)
    requested = source.copy()
    admitted = np.minimum(requested, np.maximum(capacity-updated, 0.))
    updated += admitted
    return updated, float(admitted.sum()), float((requested-admitted).sum())


def particle_face_rates(width, phib, i, j, q, vertical, depth, hx, spec, mu):
    """Separate advective slip and settling fluxes with their own upwind state.

    The settling velocity already includes hindered settling and wall effects;
    multiplying it by the advective slip closure again would count these twice.
    Opposing components retain separate conservative donor limits.
    """
    face_width=.5*(width[i]+width[j])
    up_adv,down_adv=np.where(q>=0,i,j),np.where(q>=0,j,i)
    block_adv=blocking_function(width[up_adv],spec.a)
    rate_adv=PHI_M*block_adv*qp_hat(phib[up_adv],face_width,spec.a)*np.abs(q)
    orientation=np.sign(depth[j]-depth[i])
    up_grav=np.where(orientation*(spec.rho_p-spec.rho_f)>=0,i,j)
    down_grav=np.where(orientation*(spec.rho_p-spec.rho_f)>=0,j,i)
    velocity=settling_velocity(phib[up_grav],face_width,spec.a,spec.rho_p-spec.rho_f,mu)
    q_grav=np.where(vertical,velocity*face_width*hx*orientation,0.)
    block_grav=blocking_function(width[up_grav],spec.a)
    rate_grav=PHI_M*block_grav*phib[up_grav]*np.abs(q_grav)
    return (np.r_[up_adv,up_grav],np.r_[down_adv,down_grav],np.r_[rate_adv,rate_grav],
            np.r_[np.abs(q)*block_adv,np.abs(q_grav)*block_grav])


def validate_design(cfg, design_phi, target_planned_sand_kg, case_id, output):
    if not case_id or Path(case_id).name != case_id or output.name != case_id:
        raise ValueError("Explicit case_id must equal the transport output directory name")
    if not np.isfinite(design_phi) or not 0 < design_phi < PHI_M:
        raise ValueError("Design concentration outside (0, PHI_M)")
    planned = 2650.*cfg['injection_rate_m3_s']*schedule_integral(0.,cfg['final_time_s'],cfg['final_time_s'],design_phi)
    if not np.isfinite(target_planned_sand_kg) or abs(planned-target_planned_sand_kg)>1e-8:
        raise ValueError("Concentration schedule does not match declared planned sand mass")
    return planned


def replay(directory: Path, output: Path, max_dt=.02, cfl=.25, expected_time=120., case_id=None,
           design_phi=.06, target_planned_sand_kg=225.3825, verified_source_contract=None):
    cfg = json.loads((directory / "summary.json").read_text("utf-8"))["config"]
    validate_design(cfg,design_phi,target_planned_sand_kg,case_id,output)
    reused_contract = json.loads(Path(verified_source_contract).read_bytes()) if verified_source_contract is not None else None
    if verified_source_contract is None:
        check = verify(directory, expected_time, write_report=False)
    else:
        from verified_hydraulic_reuse import load_verified
        check = load_verified(directory, expected_time, case_id, verified_source_contract)
    if check["min_leaking_pf_minus_pi_pa"] is not None and check["min_leaking_pf_minus_pi_pa"] < 0:
        raise ValueError("Positive outflow leakoff occurs below layer pore pressure")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    atomic_json(output/"hydraulic_reverification.json",check)
    if reused_contract is not None:
        atomic_json(output/"hydraulic_verification_reuse.json",{
            "contract_path":str(Path(verified_source_contract).resolve()),
            "contract_sha256":hashlib.sha256(Path(verified_source_contract).read_bytes()).hexdigest(),
            "prior_hydraulic_reverification":reused_contract["prior_hydraulic_reverification"],
            "selected_registry":reused_contract["selected_registry"],
            "fresh_independent_hydraulic_verification":False,
            "scope":reused_contract["scope"]})
    code_hashes={name:hashlib.sha256((ROOT/"code"/name).read_bytes()).hexdigest() for name in
                 ("run_proppant_history.py","proppant_closures.py","verify_hydraulic.py","local_capacity_repair.py","verified_hydraulic_reuse.py")}
    atomic_json(output/"code_sha256.json",code_hashes)
    start = time.perf_counter()
    npz_digests = {}
    npz_read_binding = dict(accepted_files_read=0,accepted_files_checked_against_prior_byte_hash=0,
        final_snapshot_read=False,final_snapshot_checked_against_prior_byte_hash=False,
        fresh_independent_hydraulic_verification=verified_source_contract is None,
        scope="Actual transport replay reads; only files with an existing byte hash are compared to that prior hash. No claim that all historical NPZ files had byte hashes.")
    def load_replay_npz(path):
        path=Path(path)
        raw=path.read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        npz_digests[str(path.resolve())]=digest
        accepted=path.parent==directory/"accepted_history"
        expected=None
        if reused_contract is not None:
            expected=(reused_contract["accepted_npz_sha256_from_existing_source_map"].get(path.name)
                if accepted else reused_contract["final_snapshot_sha256_from_existing_source_map"])
        if expected is not None and digest!=expected:
            raise ValueError("Previously verified NPZ byte fingerprint changed during transport replay: "+str(path))
        if accepted:
            npz_read_binding["accepted_files_read"]+=1
            npz_read_binding["accepted_files_checked_against_prior_byte_hash"]+=int(expected is not None)
        else:
            npz_read_binding["final_snapshot_read"]=True
            npz_read_binding["final_snapshot_checked_against_prior_byte_hash"]=expected is not None
        return np.load(io.BytesIO(raw),allow_pickle=False)
    records = json.loads((directory / "accepted_history/index.json").read_text("utf-8"))["steps"]
    cfg = json.loads((directory / "summary.json").read_text("utf-8"))["config"]
    with load_replay_npz(directory / "accepted_history" / records[0]["file"]) as seed:
        solid = np.zeros_like(seed["width_m"])
        particle_state_time_s = float(seed['time_s'])
    spec = ProppantSpec(f"70/140 phi={design_phi:.6g}", .15e-3, 2650., 1000., design_phi)
    t_end = float(cfg["final_time_s"])
    injected = rejected = planned = 0.
    stopped_s = None
    max_contraction_excess = 0.
    max_remaining_contraction_excess = 0.
    nsteps = 0
    rows = []
    progress_write_failures = []
    recovered_progress_writes = 0
    snapshots = output / "snapshots"
    snapshots.mkdir()
    repair_log = RepairLog(output)
    last_transport_frame = None
    try:
        for record in records[1:]:
            with load_replay_npz(directory / "accepted_history" / record["file"]) as file:
                a = {key: file[key] for key in file.files}
            t0, dt_h = float(a["old_time_s"]), float(a["dt_s"])
            w0, w1 = a["old_width_m"], a["width_m"]
            area = float(a["hx_m"]*a["hy_m"])
            i, j, q, vertical = hydraulic_edges(a)
            elapsed = 0.
            while elapsed < dt_h-1e-12:
                t = t0+elapsed
                transport_phase = 'pre_step'
                frac = elapsed/dt_h
                width = (1-frac)*w0+frac*w1
                volume = width*area
                phib = np.divide(solid, PHI_M*volume, out=np.zeros_like(solid), where=volume>0)
                if np.any(solid < -1e-14):
                    raise RuntimeError("Negative retained particle volume")
                if np.any(over_capacity(solid, PHI_M*volume)):
                    # A pre-step correction uses the frame that produced this
                    # state, never the unrelated next hydraulic interval's q.
                    if (last_transport_frame is None or
                        abs(last_transport_frame['time_s']-t)>1e-8 or
                        not np.array_equal(last_transport_frame['width'],width)):
                        raise RuntimeError("Pre-step capacity conflict has no matching preceding transport frame")
                    solid,event=repair(solid,last_transport_frame,PHI_M,spec.d_p,'pre_step')
                    repair_log.record(event)
                    phib=np.divide(solid,PHI_M*volume,out=np.zeros_like(solid),where=volume>0)
                upstream,downstream,rates,transport_q=particle_face_rates(
                    width,phib,i,j,q,vertical,a["depth_m"],float(a["hx_m"]),spec,cfg["viscosity_pa_s"])
                # Stability uses the linear upper bound of the proppant flux,
                # including on cells that contain only a small number of grains.
                outq = np.bincount(upstream, weights=transport_q, minlength=len(solid))
                moving = (outq > 0) & (volume > 0) & (solid > 1e-18)
                stable = float(np.min(volume[moving]/outq[moving]))*cfl if moving.any() else max_dt
                dt = min(max_dt, stable, dt_h-elapsed)
                future_breaks = [x-t for x in (.25*t_end, .625*t_end, t_end) if x-t > 1e-10]
                if future_breaks:
                    dt = min(dt, min(future_breaks))
                if not np.isfinite(dt) or dt < 1e-10:
                    raise RuntimeError("Transport timestep collapsed")
                end_fraction = (elapsed+dt)/dt_h
                next_volume = ((1-end_fraction)*w0+end_fraction*w1)*area
                potential_source = a["source_m3_s"]*schedule_integral(t, t+dt, t_end, spec.phi_inj)
                planned += float(potential_source.sum())
                source = potential_source if stopped_s is None else np.zeros_like(solid)
                previous_total = float(solid.sum())
                solid, admitted, denied = conservative_transfer(solid, next_volume, upstream, downstream, rates*dt, source)
                particle_state_time_s = t+dt
                transport_phase = 'post_step'
                injected += admitted
                rejected += float(potential_source.sum())-admitted
                if denied > 1e-12 and stopped_s is None:
                    stopped_s = t+dt
                assert abs(solid.sum()-previous_total-admitted) < 1e-12
                excess = float(np.max(solid-PHI_M*next_volume))
                max_contraction_excess = max(max_contraction_excess, excess)
                next_width=((1-end_fraction)*w0+end_fraction*w1)
                frame=make_frame(t+dt,width,next_width,area,i,j,q,a['active'],
                                 a['x_m'],a['depth_m'],a['hx_m'],a['hy_m'])
                if np.any(over_capacity(solid,PHI_M*next_volume)):
                    solid,event=repair(solid,frame,PHI_M,spec.d_p,'post_step')
                    repair_log.record(event)
                max_remaining_contraction_excess=max(max_remaining_contraction_excess,
                    float(np.max(solid-PHI_M*next_volume)))
                last_transport_frame=frame
                nsteps += 1
                elapsed += dt
            mass_err = abs(float(solid.sum())-injected)/max(injected, 1e-15)
            wp = solid/(PHI_M*area)
            row = dict(time_s=float(a["time_s"]), planned_sand_kg=planned*spec.rho_p,
                       admitted_sand_kg=injected*spec.rho_p, withheld_sand_kg=rejected*spec.rho_p,
                       retained_sand_kg=float(solid.sum())*spec.rho_p, relative_solid_balance=mass_err,
                       A_p_cell_m2=float(np.sum(wp>=spec.d_p)*area), max_phib=float(np.max(np.divide(wp,w1,out=np.zeros_like(wp),where=w1>0))))
            rows.append(row)
            progress = {**row,"target_planned_sand_kg":target_planned_sand_kg,
                        "sand_addition_stopped_at_s":stopped_s,"case_id":case_id}
            save=atomic_json(output/"progress.json",progress,critical=False)
            if not save['updated']:progress_write_failures.append(save)
            elif save['attempts']>1:recovered_progress_writes+=1
            if any(abs(float(a["time_s"])-ts)<1e-7 for ts in (30.,60.,90.,120.)):
                np.savez_compressed(snapshots/f"sand_{float(a['time_s']):06.1f}s.npz", solid_volume_m3=solid, w_p_m=wp, width_m=w1,
                                    x_m=a["x_m"], depth_m=a["depth_m"], nx=a["nx"], ny=a["ny"], time_s=a["time_s"])
        if not rows or abs(rows[-1]["time_s"]-t_end)>1e-8:
            raise RuntimeError("Hydraulic replay did not reach declared end")
        if abs(planned*spec.rho_p-target_planned_sand_kg)>1e-6:
            raise RuntimeError("Replayed source schedule differs from target planned sand mass")
        final = directory/f"state_{t_end:09.3f}s.npz"
        with load_replay_npz(final) as z:
            nx, ny = int(z["nx"]), int(z["ny"])
            order = np.argsort(z["depth_m"].reshape(ny,nx)[:,0])
            reshape = lambda values: np.asarray(values).reshape(ny,nx)[order]
            active = reshape(z["active"])
            width = np.where(active, reshape(z["aperture_m"]), 0.)
            phib = np.divide(reshape(solid), PHI_M*area*width, out=np.zeros_like(width), where=width>0)
            fields = output/"fields.npz"
            np.savez_compressed(fields, phib=phib, solid_volume_m3=reshape(solid), width_m=width, fracture=active,
                                fill_fraction=reshape(z["fill_fraction"]), x_m=z["x_m"].reshape(ny,nx)[0],
                                u_m=z["depth_m"].reshape(ny,nx)[order,0], sigma_h_pa=reshape(z["stress_pa"]),
                                d_p_m=spec.d_p, phi_inj=spec.phi_inj, scheme_index=1, scheme_name=spec.name,
                                case_id=case_id or directory.name, snapshot_sha256=npz_digests[str(final.resolve())],
                                source_mode="hydraulic_source_cell", source_x_m=z["source_actual_x_m"],
                                source_u_m=z["source_actual_depth_m"], t_end_s=t_end)
        report = {"passed": True, "hydraulic_directory": str(directory.resolve()), "final_snapshot": str(final.resolve()),
                  "code_sha256":code_hashes,
                  "diagnostic_progress_updates_failed":len(progress_write_failures),
                  "diagnostic_progress_failure_records":progress_write_failures,
                  "diagnostic_progress_updates_recovered_after_retry":recovered_progress_writes,
                  "t_end_s": t_end, "particle_diameter_m": spec.d_p, "design_phi": spec.phi_inj,
                  "planned_sand_kg": planned*spec.rho_p, "admitted_sand_kg": injected*spec.rho_p,
                  "target_planned_sand_kg": target_planned_sand_kg,
                  "actual_sand_equals_plan": abs(injected*spec.rho_p-target_planned_sand_kg)<=1e-6,
                  "comparison_policy": "Equal planned mass; actual admitted mass and withheld mass reported separately. No compensating injection.",
                  "withheld_sand_kg": rejected*spec.rho_p, "sand_addition_stopped_at_s": stopped_s,
                  "carrier_injection_continues_after_sand_stop": True,
                  "relative_solid_balance": rows[-1]["relative_solid_balance"], "substeps": nsteps,
                  "max_substep_s": max_dt, "CFL": cfl, "max_contraction_excess_m3": max_contraction_excess,
                  "runtime_s": time.perf_counter()-start,
                  "coupling": "One-way hydraulic history; no feedback of particles on pressure, viscosity, aperture or Carter coefficient.",
                  "closure_scope": "Inherited analytical proxy closures; actual EHL face flux; conservative capacity limiter; no artificial distributed fluid sink.",
                  "source_policy": "Exact hydraulic source cell; local radius=2 m historical source was not reused because it changes the known transient source term."}
        report['transport_method']=METHOD
        report['raw_contraction_excess_m3']=max_contraction_excess
        report['max_remaining_contraction_excess_m3']=max_remaining_contraction_excess
        report['local_capacity_repair']=repair_log.summary
        report['local_capacity_repair']['cumulative_transferred_fraction_of_final_retained']=repair_log.summary['cumulative_transferred_volume_m3']/max(injected,1e-300)
        report['verified_source_contract']=str(verified_source_contract) if verified_source_contract is not None else None
        report['closure_scope']+=' Explicit conservative redistribution on the wet connected grid with retained mass: one-hop first, nearest-capacity connected-grid path release only when needed; bridge-zero, against-carrier volumes and total path distances recorded separately. This extra rearrangement is not the original particle flux closure or coupled contact mechanics.'
        report["local_capacity_repair_events_sha256"]=hashlib.sha256((output/"local_capacity_repair_events.jsonl").read_bytes()).hexdigest()
        report["hydraulic_verification_reused"]=reused_contract is not None
        atomic_json(output/"summary.json",report)
        return report
    except BaseException as error:
        np.savez_compressed(output/"failed_last_particle_state.npz", solid_volume_m3=solid)
        atomic_json(output/"failure.json",{"passed": False,"error":str(error),"error_type":type(error).__name__,
                         "failure_kind":"output_io" if isinstance(error,OSError) else "transport_or_input",
                         "last_completed_step_s": rows[-1]["time_s"] if rows else None,
                         "planned_sand_kg":planned*spec.rho_p,"target_planned_sand_kg":target_planned_sand_kg,
                         "sand_addition_stopped_at_s":stopped_s,
                         "diagnostic_progress_failure_records":progress_write_failures,
                         "admitted_sand_kg":injected*spec.rho_p,"withheld_sand_kg":rejected*spec.rho_p,
                         "transport_method":METHOD,"local_capacity_repair":repair_log.summary,
                         "raw_contraction_excess_m3":max_contraction_excess,
                         "max_remaining_contraction_excess_m3":max_remaining_contraction_excess,
                         "actual_transport_time_s":particle_state_time_s,
                         "failure_transport_phase":transport_phase if "transport_phase" in locals() else 'initialization'})
        raise
    finally:
        atomic_json(output/"local_capacity_repair_summary.json",repair_log.summary)
        atomic_json(output/"npz_read_binding.json",npz_read_binding)
        if rows:
            atomic_csv(output/"history.csv",rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--hydraulic",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--max-dt",type=float,default=.02)
    parser.add_argument("--case-id",required=True)
    parser.add_argument("--design-phi",type=float,required=True)
    parser.add_argument("--target-planned-sand-kg",type=float,default=225.3825)
    parser.add_argument("--verified-source-contract",type=Path)
    args=parser.parse_args()
    print(json.dumps(replay(args.hydraulic,args.output,args.max_dt,case_id=args.case_id,
                           design_phi=args.design_phi,target_planned_sand_kg=args.target_planned_sand_kg,
                           verified_source_contract=args.verified_source_contract),indent=2))
