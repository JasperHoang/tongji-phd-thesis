"""Isolated GPU callback entry around the frozen v65 CPU diagnostic."""
from pathlib import Path
import importlib.util
import os
import sys
import time
import traceback
from gpu_session import ASCII_ROOT, GPUSession, LocalRuntime, write_report

OUT = Path(__file__).resolve().parents[2]
SINGLE = Path(r'G:\thesis_code\Fortran转Python_sr311\single_fracture')


def main():
    started = time.perf_counter()
    output = Path(sys.argv[sys.argv.index('--output')+1]).resolve()
    output.relative_to(OUT/'a112')
    # The frozen main creates output with exist_ok=False. The lifecycle report
    # lives beside it, so even import/initialization failures can be recorded.
    report_path = output.parent/'gpu_session.json'
    if report_path.exists():
        raise FileExistsError('Preserve existing GPU evidence; do not overwrite')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '1'
    session = None
    report = {'status': 'initializing', 'pid': os.getpid(), 'numerical_entry': str(OUT/'code/accelerated_volume_v65/candidate_probe.py'),
              'temp_directory': str(ASCII_ROOT/'gpu112'), 'automatic_formal_launch': False}
    code = 1
    try:
        with LocalRuntime(ASCII_ROOT/'gpu112'):
            sys.path.insert(0, str(SINGLE))
            from bootstrap import load_solver
            load_solver()
            import solver_compat
            import pyfrac.controller as controller
            from gpu_elasticity import install_gpu_elasticity
            session = GPUSession(solver_compat, controller, install_gpu_elasticity).install()
            try:
                spec = importlib.util.spec_from_file_location('gpu112_frozen_v65', OUT/'code/accelerated_volume_v65/candidate_probe.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                code = module.main()
                report['status'] = 'diagnostic_returned'
                report['diagnostic_return_code'] = code
            finally:
                session.close()
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        report['complete_entry_wall_s'] = time.perf_counter()-started
        if session is not None:
            report['gpu_session'] = session.report()
        write_report(report_path, report)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
