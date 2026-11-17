"""Run original proppant solver with an explicitly fingerprinted experiment registry."""
from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'research/b106_proppant_transport_20261026'))
import run_b106_proppant as p
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--registry',type=Path,required=True)
    a,rest=ap.parse_known_args();p.REGISTRY=a.registry.resolve()
    sys.argv=[sys.argv[0],*rest];p.main()
