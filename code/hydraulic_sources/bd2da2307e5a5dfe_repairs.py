"""Experimental native implicit front/EHL coupling, fixed accepted geometry.

No pressure clipping; no changes to the native outer iteration stopping rule.
Only declare this candidate ready after its complete dependencies are tested.
"""
from pathlib import Path
import importlib.util
import json
import sys

IMPLEMENTED_MODES = ('implicit_incremental_contact',)
SOURCE_DEPENDENCIES = ('base_repairs.py', 'front_adapter.py', 'pressure_observer.py',
    'stable_area.py', 'stable_area_implicit.py', 'balanced_time_steps.py',
    'contact_traction.py', 'implicit_front_adapter.py',
    'incremental_front_contract.py', 'incremental_edge_front.py')


def load(name):
    path = Path(__file__).with_name(name+'.py')
    key = 'b106_v11_'+name
    spec = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


class Composite:
    def __init__(self, output):
        self.output = Path(output)
        self.base = self.scheduler = self.area = self.geometry = None

    def install(self):
        self.output.mkdir(parents=True, exist_ok=True)
        self.base = load('base_repairs').install_repair('contact_traction', self.output)
        if self.base.front_adapter is not None or self.base.area_adapter is not None:
            raise RuntimeError('Explicit adapter must not be installed for the implicit candidate')
        self.scheduler = load('balanced_time_steps').install_balanced_time_steps(self.output/'balanced_time_steps')
        self.area = load('stable_area_implicit').install_stable_area(self.output/'stable_area_implicit')
        self.geometry = load('implicit_front_adapter').install_implicit_front(self.output/'implicit_front')
        (self.output/'composition.json').write_text(json.dumps({
            'mode': 'implicit_incremental_contact', 'front_scheme': 'implicit',
            'installed': True, 'native_front_ehl_outer_loop_retained': True,
            'native_outer_stopping_criterion_changed': False,
            'explicit_geometry_adapter_installed': False,
            'post_ehl_closed_append_disabled': True,
            'returned_closed_is_ehl_active_set': True,
            'pressure_face_discretization_changed': False,
            'original_guard_retained': True, 'pde_validated': False
        }, indent=2)+'\n', encoding='utf-8')
        return self

    def uninstall(self):
        for name in ('geometry', 'area', 'scheduler', 'base'):
            component = getattr(self, name)
            if component is not None:
                component.uninstall()
                setattr(self, name, None)


def install_repair(mode, output_dir):
    if mode not in IMPLEMENTED_MODES:
        raise ValueError(f'Unsupported mode {mode}')
    adapter = Composite(output_dir)
    try:
        return adapter.install()
    except BaseException as error:
        try:
            adapter.uninstall()
        except BaseException as cleanup:
            error.add_note(f'Implicit composite cleanup also failed: {type(cleanup).__name__}: {cleanup}')
        raise
