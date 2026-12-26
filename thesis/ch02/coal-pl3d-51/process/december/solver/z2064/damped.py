"""Relax only the trial guess entering the existing implicit map."""
import json
def install(context):
    coupling=context['coupling']
    coupling.relaxation=.45
    (context['output']/'trial_controls.json').write_text(json.dumps(dict(method='fixed trial width relaxation',relaxation=.45,unrelaxed_tolerance_unchanged=True)),encoding='utf8')
