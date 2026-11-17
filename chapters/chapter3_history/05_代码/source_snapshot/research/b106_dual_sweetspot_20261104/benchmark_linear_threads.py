"""Resource-only timing of an existing completed case's linear system.

This creates no production result and changes no equations or tolerances.
Concurrent workload means the timings are indicative, not a hardware benchmark.
"""
from pathlib import Path
import os,sys,json,time,dataclasses
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
sys.path[:0]=[str(ROOT),str(PROJECT/'research/b106_productivity_20261027')]
import numpy as np
import scipy.sparse as sp
from config import Config,DAY
from case_input import load_case
from layer_props import load_layer_table
from model import build_model
from system import System
import pardiso_reuse
pardiso_reuse.install()

def main():
    case=load_case('u020',1,PROJECT/'research/b106_proppant_transport_20261026/outputs/batch134')
    cfg=dataclasses.replace(Config(),mode='actual')
    b=build_model(case,load_layer_table(cfg,ROOT/'outputs/geology_tables/layer_table_G1.csv'),cfg)
    s=System(b.model,3e6)
    try:
        with np.load(ROOT/'outputs/batch134_G1/u020_s1_actual/matrix_time_fields.npz') as z:dm=z['D_matrix_Pa'][-1].ravel()
        with np.load(ROOT/'outputs/batch134_G1/u020_s1_actual/fields.npz') as z:df=z['D_frac_Pa'][-1]
        D=np.concatenate([dm,df]);T=s.trans(*s.coeffs(D));n=s.free.size;sd=s.store[s.free]/DAY
        tf,tx=T[s.ff],T[s.fx];ux=s.uid[s.fx_free[s.fx]]
        diag=sd+np.bincount(s.uid[s.a[s.ff]],tf,n)+np.bincount(s.uid[s.b[s.ff]],tf,n)+np.bincount(ux,tx,n)
        data=np.bincount(s.inv,weights=np.concatenate([-tf,diag]),minlength=s.rows_u.size)
        U=sp.csr_matrix((data,s.cols_u,s.indptr),shape=(n,n))
        rhs=sd*D[s.free]+np.bincount(ux,tx*s.dp,n)
        t=time.perf_counter();s.solver.factorize(U);factor=time.perf_counter()-t
        times=[]
        for _ in range(25):
            t=time.perf_counter();x=s.solver.solve(U,rhs);times.append(time.perf_counter()-t)
        rel=float(np.abs(U@x+U.T@x-U.diagonal()*x-rhs).max()/np.abs(rhs).max())
        out={'MKL_NUM_THREADS':os.environ.get('MKL_NUM_THREADS'),'unknowns':n,'factorization_s':factor,
             'backsolve_median_s':float(np.median(times[1:])),'backsolve_mean_s':float(np.mean(times[1:])),
             'relative_residual':rel,'scope':'Resource-only timing while other numerical jobs run; no scientific production output.'}
        dest=ROOT/'evidence/thread_timing';dest.mkdir(exist_ok=True)
        (dest/f"threads{out['MKL_NUM_THREADS']}.json").write_text(json.dumps(out,indent=2),encoding='utf-8')
        print(json.dumps(out,indent=2))
    finally:s.close()

if __name__=='__main__':main()
