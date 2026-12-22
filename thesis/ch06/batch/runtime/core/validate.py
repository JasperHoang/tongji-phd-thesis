"""Run V6 regression tests and optionally the reproducible numerical benchmarks."""
from __future__ import annotations
import argparse
import io
import json
from pathlib import Path
import sys
import unittest
from datetime import datetime, timezone
import numpy as np
import scipy

HERE = Path(__file__).resolve().parent


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmarks', action='store_true')
    p.add_argument('--production-mesh', action='store_true')
    args = p.parse_args()
    output = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(HERE/'tests'))
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    report = {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
              'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__,
              'tests_run': result.testsRun, 'failures': len(result.failures),
              'errors': len(result.errors), 'skipped': len(result.skipped),
              'passed': result.wasSuccessful()}
    (HERE/'docs').mkdir(exist_ok=True)
    (HERE/'docs'/'validation_tests.log').write_text(output.getvalue(), encoding='utf-8')
    (HERE/'docs'/'validation_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(output.getvalue())
    if not result.wasSuccessful():
        return 1
    if args.benchmarks or args.production_mesh:
        from benchmark_numerics import run_benchmarks
        benchmarks = run_benchmarks(args.production_mesh)
        (HERE/'docs'/'numerical_benchmarks.json').write_text(json.dumps(benchmarks, indent=2), encoding='utf-8')
        print('Numerical benchmarks: PASS')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
