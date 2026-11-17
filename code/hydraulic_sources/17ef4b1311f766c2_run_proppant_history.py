"""Conservative, one-way proppant replay on accepted 0--120 s PL3D history.

Fluid face rates come from the actual EHL assembly. No balancing sink is added.
The inherited analytical transport closures are approximations, not the full
Dontsov--Peirce constitutive tables. Solids cannot leave through Carter leakoff.
The fluid source cell is also the particle source. If injection cannot fit, stop
adding sand and continue the declared carrier-fluid schedule; record this event.
If aperture contraction alone overfills a cell, report a coupling failure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import numpy as np
from scipy.sparse import csr_matrix, triu
from proppant_closures import PHI_M, ProppantSpec, blocking_function, qp_hat, settling_velocity
from verify_hydraulic import verify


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


def replay(directory: Path, output: Path, max_dt=.02, cfl=.25, expected_time=120., case_id=None):
    check = verify(directory, expected_time)
    if check["min_leaking_pf_minus_pi_pa"] is not None and check["min_leaking_pf_minus_pi_pa"] < 0:
        raise ValueError("Positive outflow leakoff occurs below layer pore pressure")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    code_hashes={name:hashlib.sha256((ROOT/"code"/name).read_bytes()).hexdigest() for name in
                 ("run_proppant_history.py","proppant_closures.py","verify_hydraulic.py")}
    (output/"code_sha256.json").write_text(json.dumps(code_hashes,indent=2),"utf-8")
    start = time.perf_counter()
    records = json.loads((directory / "accepted_history/index.json").read_text("utf-8"))["steps"]
    cfg = json.loads((directory / "summary.json").read_text("utf-8"))["config"]
    with np.load(directory / "accepted_history" / records[0]["file"], allow_pickle=False) as seed:
        solid = np.zeros_like(seed["width_m"])
    spec = ProppantSpec("70/140 phi=0.06", .15e-3, 2650., 1000., .06)
    t_end = float(cfg["final_time_s"])
    injected = rejected = planned = 0.
    stopped_s = None
    max_contraction_excess = 0.
    nsteps = 0
    rows = []
    snapshots = output / "snapshots"
    snapshots.mkdir()
    try:
        for record in records[1:]:
            with np.load(directory / "accepted_history" / record["file"], allow_pickle=False) as file:
                a = {key: file[key] for key in file.files}
            t0, dt_h = float(a["old_time_s"]), float(a["dt_s"])
            w0, w1 = a["old_width_m"], a["width_m"]
            area = float(a["hx_m"]*a["hy_m"])
            i, j, q, vertical = hydraulic_edges(a)
            elapsed = 0.
            while elapsed < dt_h-1e-12:
                t = t0+elapsed
                frac = elapsed/dt_h
                width = (1-frac)*w0+frac*w1
                volume = width*area
                phib = np.divide(solid, PHI_M*volume, out=np.zeros_like(solid), where=volume>0)
                if np.any(phib > 1.+1e-8) or np.any(solid < -1e-14):
                    raise RuntimeError("One-way aperture history cannot contain the retained particle volume; mechanical feedback required")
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
                injected += admitted
                rejected += float(potential_source.sum())-admitted
                if denied > 1e-12 and stopped_s is None:
                    stopped_s = t+dt
                assert abs(solid.sum()-previous_total-admitted) < 1e-12
                excess = float(np.max(solid-PHI_M*next_volume))
                max_contraction_excess = max(max_contraction_excess, excess)
                if excess > 1e-10:
                    raise RuntimeError("Aperture contraction traps more than maximum packing: one-way coupling invalid here")
                nsteps += 1
                elapsed += dt
            mass_err = abs(float(solid.sum())-injected)/max(injected, 1e-15)
            wp = solid/(PHI_M*area)
            row = dict(time_s=float(a["time_s"]), planned_sand_kg=planned*spec.rho_p,
                       admitted_sand_kg=injected*spec.rho_p, withheld_sand_kg=rejected*spec.rho_p,
                       retained_sand_kg=float(solid.sum())*spec.rho_p, relative_solid_balance=mass_err,
                       A_p_cell_m2=float(np.sum(wp>=spec.d_p)*area), max_phib=float(np.max(np.divide(wp,w1,out=np.zeros_like(wp),where=w1>0))))
            rows.append(row)
            if any(abs(float(a["time_s"])-ts)<1e-7 for ts in (30.,60.,90.,120.)):
                np.savez_compressed(snapshots/f"sand_{float(a['time_s']):06.1f}s.npz", solid_volume_m3=solid, w_p_m=wp, width_m=w1,
                                    x_m=a["x_m"], depth_m=a["depth_m"], nx=a["nx"], ny=a["ny"], time_s=a["time_s"])
        if not rows or abs(rows[-1]["time_s"]-t_end)>1e-8:
            raise RuntimeError("Hydraulic replay did not reach declared end")
        final = directory/f"state_{t_end:09.3f}s.npz"
        with np.load(final, allow_pickle=False) as z:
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
                                case_id=case_id or directory.name, snapshot_sha256=hashlib.sha256(final.read_bytes()).hexdigest(),
                                source_mode="hydraulic_source_cell", source_x_m=z["source_actual_x_m"],
                                source_u_m=z["source_actual_depth_m"], t_end_s=t_end)
        report = {"passed": True, "hydraulic_directory": str(directory.resolve()), "final_snapshot": str(final.resolve()),
                  "code_sha256":code_hashes,
                  "t_end_s": t_end, "particle_diameter_m": spec.d_p, "design_phi": spec.phi_inj,
                  "planned_sand_kg": planned*spec.rho_p, "admitted_sand_kg": injected*spec.rho_p,
                  "withheld_sand_kg": rejected*spec.rho_p, "sand_addition_stopped_at_s": stopped_s,
                  "carrier_injection_continues_after_sand_stop": True,
                  "relative_solid_balance": rows[-1]["relative_solid_balance"], "substeps": nsteps,
                  "max_substep_s": max_dt, "CFL": cfl, "max_contraction_excess_m3": max_contraction_excess,
                  "runtime_s": time.perf_counter()-start,
                  "coupling": "One-way hydraulic history; no feedback of particles on pressure, viscosity, aperture or Carter coefficient.",
                  "closure_scope": "Inherited analytical proxy closures; actual EHL face flux; conservative capacity limiter; no artificial distributed fluid sink.",
                  "source_policy": "Exact hydraulic source cell; local radius=2 m historical source was not reused because it changes the known transient source term."}
        (output/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),"utf-8")
        return report
    except BaseException as error:
        np.savez_compressed(output/"failed_last_particle_state.npz", solid_volume_m3=solid)
        (output/"failure.json").write_text(json.dumps({"passed": False,"error":str(error),"last_completed_step_s": rows[-1]["time_s"] if rows else None,
                         "admitted_sand_kg":injected*spec.rho_p,"withheld_sand_kg":rejected*spec.rho_p},indent=2),"utf-8")
        raise
    finally:
        if rows:
            with (output/"history.csv").open("w",encoding="utf-8-sig",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--hydraulic",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--max-dt",type=float,default=.02)
    args=parser.parse_args()
    print(json.dumps(replay(args.hydraulic,args.output,args.max_dt),indent=2))
