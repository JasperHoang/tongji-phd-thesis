"""Bounded passive capture of rejected reconstruction inputs; never change results."""
import json
from pathlib import Path
import numpy as np


def install(output):
    import incremental_edge_front as edge
    original = edge.reconstruct_from_increment
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seen = set()

    def trace(old, delta):
        try:
            return original(old, delta)
        except edge.UnsupportedGeometry as error:
            reason = str(error)
            if reason not in seen and len(seen) < 3:
                number = len(seen)
                seen.add(reason)
                # Diagnostics must not substitute a different solver exception.
                try:
                    path = output / f'rejected_{number:03d}.npz'
                    np.savez_compressed(path, delta=delta, Ffront=old.Ffront,
                        w=old.w, closed=old.closed, EltChannel=old.EltChannel,
                        EltCrack=old.EltCrack, EltRibbon=old.EltRibbon,
                        CenterCoor=old.mesh.CenterCoor, VertexCoor=old.mesh.VertexCoor,
                        Connectivityedgesnodes=old.mesh.Connectivityedgesnodes,
                        Connectivityelemedges=old.mesh.Connectivityelemedges,
                        Connectivityedgeselem=old.mesh.Connectivityedgeselem,
                        hx=old.mesh.hx, hy=old.mesh.hy, EltArea=old.mesh.EltArea)
                    path.with_suffix('.json').write_text(json.dumps({
                        'reason': reason, 'old_time_s': float(old.time),
                        'diagnostic_only': True, 'original_exception_reraised': True,
                        'scientific_arrays_modified': False,
                        'reconstructor_module': edge.__file__,
                    }, indent=2), encoding='utf-8')
                except Exception:
                    pass
            raise

    edge.reconstruct_from_increment = trace

    def uninstall():
        assert edge.reconstruct_from_increment is trace
        edge.reconstruct_from_increment = original
    return uninstall
