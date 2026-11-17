"""Explicit task paths for reproducible figures and analysis; no shell state assumed."""
from pathlib import Path
import os,sys,runpy
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
def setup():
    defaults={'B106_PROJECT':PROJECT,'DSS_SWEETSPOT_CSV':ROOT/'working_scripts/dss_scripts/data/B106_layers_sweetspot.csv',
              'DSS_OUT':ROOT/'outputs/main','DSS_COUPLED_DIR':ROOT/'outputs/batch134_G1',
              'DSS_GEO_DIR':ROOT/'outputs/geo_ref_G1_h2_L30','DSS_LAYER_TABLE':ROOT/'outputs/geology_tables/layer_table_G1.csv'}
    for k,v in defaults.items():os.environ.setdefault(k,str(v))
    sys.path.insert(0,str(ROOT/'working_scripts/dss_scripts'))
if __name__=='__main__':
    setup();script=sys.argv.pop(1);runpy.run_path(str(ROOT/'working_scripts/dss_scripts'/script),run_name='__main__')
