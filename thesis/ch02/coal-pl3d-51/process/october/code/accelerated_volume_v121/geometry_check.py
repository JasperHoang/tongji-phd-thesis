"""Independent actual-front checks; never alter a returned field."""
import numpy as np


def inspect(old, candidate):
    from verify_delivery import independent_front_geometry as original_geometry
    from exact_geometry import validator
    independent_front_geometry=validator()

    def data(fr):
        m=fr.mesh
        fill=np.zeros(m.NumberOfElts)
        fill[fr.EltChannel]=1.
        fill[fr.EltTip]=fr.FillF
        return {'front_segments_m':fr.Ffront,'fill_fraction':fill,
                'x_m':m.CenterCoor[:,0],'depth_m':m.CenterCoor[:,1],
                'hx_m':m.hx,'hy_m':m.hy}

    # Read-only counterfactual: preserve original rejection, never alter fields.
    try:
        _,legacy=original_geometry(data(candidate))
    except ValueError as error:
        legacy={'passed':False,'error':str(error)}
    before,old_audit=independent_front_geometry(data(old))
    after,new_audit=independent_front_geometry(data(candidate))
    retreat=float(before.difference(after).area)
    retained=not bool(np.setdiff1d(old.EltCrack,candidate.EltCrack).size)
    passed=old_audit['passed'] and new_audit['passed'] and retreat<=1.e-8 and retained
    return {'passed':bool(passed),'old':old_audit,'new':new_audit,
            'receded_area_m2':retreat,'old_occupied_cells_retained':retained,
            'original_candidate_geometry':legacy,
            'endpoint_identity':'exact binary64 coordinates; no snapping, dropped edges or moved points',
            'original_validator_sha256':independent_front_geometry.original_source_sha256}
