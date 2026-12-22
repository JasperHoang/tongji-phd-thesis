"""Linear-in-time starting guess; all current V6 equations/acceptance retained."""
from __future__ import annotations
import inspect
import textwrap
import types
import numpy as np
import solver


def extrapolated_guess(sim, old, dt):
    pressure = sim.grid.pack(old.p,old.p_face,old.fracture_flux)
    saturation,displacement = old.Sw.copy(),old.u.copy()
    previous = getattr(sim,'predictor_previous',None)
    if previous is None or not previous.t < old.t:
        return pressure,saturation,displacement
    ratio = min(dt/(old.t-previous.t),1.)
    previous_pressure = sim.grid.pack(previous.p,previous.p_face,previous.fracture_flux)
    p = pressure+ratio*(pressure-previous_pressure)
    s = saturation+ratio*(saturation-previous.Sw)
    u = displacement+ratio*(displacement-previous.u)
    if (not all(np.isfinite(a).all() for a in (p,s,u)) or (p[sim.grid.is_pressure]<=0).any()
        or ((s<0)|(s>1)).any() or (sim.pore_volume(p[:sim.mesh.n_cells],u)<=0).any()):
        return pressure,saturation,displacement
    return p,s,u


def install_predictor(sim):
    """Change only the three initial iterates, via a checked single replacement."""
    source = textwrap.dedent(inspect.getsource(solver.HMSimulator.trial_step))
    old = '''    pa = self.grid.pack(old.p, old.p_face, old.fracture_flux)
    self.grid.set_pressure_boundaries(pa, self.p0)
    sw, u = old.Sw.copy(), old.u.copy()
'''
    new = '''    pa, sw, u = extrapolated_guess(self, old, dt)
    self.grid.set_pressure_boundaries(pa, self.p0)
'''
    assert source.count(old) == 1
    namespace = dict(vars(solver))
    namespace['extrapolated_guess'] = extrapolated_guess
    exec(compile(source.replace(old,new),str(__file__)+'::unchanged_V6_equations','exec'),namespace)
    sim.trial_step = types.MethodType(namespace['trial_step'],sim)
