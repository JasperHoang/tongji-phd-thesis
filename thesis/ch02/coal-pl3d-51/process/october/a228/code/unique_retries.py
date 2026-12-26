"""Replace capped duplicate retries with distinct halved attempts; retain guards."""
import ast
import importlib
import inspect
import textwrap


def revised_function(original, maximum_s):
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    changed = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == 'i':
            first = node.body[0]
            if isinstance(first, ast.If) and ast.unparse(first.test) == 'status not in [18]':
                node.body[0] = ast.parse(
                    f'tmStp_to_attempt = min(timeStep, {float(maximum_s)!r}, self.sim_prop.finalTime-Frac.time) * (0.5 ** i)'
                ).body[0]
                changed += 1
    if changed != 1:
        raise ValueError('Unexpected native retry implementation; refusing patch')
    ast.fix_missing_locations(tree)
    scope = dict(original.__globals__)
    exec(compile(tree, '<distinct-halved-time-step-retries>', 'exec'), scope)
    return scope[original.__name__]


class UniqueRetries:
    def __init__(self, maximum_s):
        self.maximum_s = maximum_s

    def install(self):
        module = importlib.import_module('pyfrac.controller')
        self.owner = module.Controller
        self.original = self.owner.advance_time_step
        # Keep scheduler/cache wrappers and the native function's own globals.
        self.core = inspect.unwrap(self.original)
        self.previous = self.core.__code__
        self.patched = revised_function(self.core, self.maximum_s).__code__
        if self.patched.co_freevars != self.previous.co_freevars:
            raise ValueError('Retry method closure changed')
        self.core.__code__ = self.patched
        return self

    def uninstall(self):
        if self.owner.advance_time_step is not self.original or self.core.__code__ is not self.patched:
            raise RuntimeError('Foreign retry method; refusing overwrite')
        self.core.__code__ = self.previous
