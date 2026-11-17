"""Run one fresh rate case using the current guarded solver and bounded BLAS."""
from pathlib import Path
import argparse,json,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--threads',type=int,default=4)
    args=ap.parse_args()
    import run_hydraulic
    from threadpoolctl import threadpool_limits,threadpool_info
    sys.argv=[str(ROOT/'code/run_hydraulic.py'),'--config',str(args.config),'--output',str(args.output)]
    with threadpool_limits(limits=args.threads):
        print(json.dumps({'runtime_threadpools':threadpool_info()},ensure_ascii=False),flush=True)
        return run_hydraulic.main()

if __name__=='__main__': raise SystemExit(main())
