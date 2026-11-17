"""Portable frozen-field P_C and production comparison; no transient solver calls."""
from __future__ import annotations
import ast,csv,hashlib,json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]

def main():
    cases=json.loads((ROOT/'atlas/tables/case_data.json').read_text('utf-8'))
    freeze=json.loads((ROOT/'data/leakoff_120s/predictions/prediction_freeze.json').read_text('utf-8'))
    expected={r['case_id']:r for r in freeze['cases']}
    source=ROOT/'code/leakoff_snapshot/freeze_pc.py'
    parsed=ast.parse(source.read_text('utf-8'))
    func=next(x for x in parsed.body if isinstance(x,ast.FunctionDef) and x.name=='solve_pc')
    # Execute only the saved pure sparse-system function, without importing the run driver.
    scope={'np':np,'coo_matrix':coo_matrix,'diags':diags,'spsolve':spsolve}
    exec(compile(ast.Module(body=[func],type_ignores=[]),str(source),'exec'),scope)
    outputs=[]
    for case in cases:
        cid=case['case_id'];f=ROOT/'data/leakoff_120s/predictions'/f'{cid}_initial_fields.npz'
        for mode,key in [('actual','Np30_m3'),('infinite','Np30_reference_m3')]:
            production=json.loads((ROOT/f'data/leakoff_120s/productivity/{cid}_s1_{mode}/summary.json').read_text('utf-8'))
            assert production['case_id']==cid
            assert abs(production['report']['30d']['Np_sc_m3']-case[key])<1e-10
        assert hashlib.sha256(f.read_bytes()).hexdigest()==freeze['initial_field_sha256'][f.name]
        with np.load(f,allow_pickle=False) as a:
            d,res=scope['solve_pc'](a['row'],a['col'],a['C_init_um2cm']*1e-14,a['g_m3_per_m2'],a['perf'],float(a['hx_m']),float(a['hz_m']))
            val=float(float(a['hx_m'])*float(a['hz_m'])*np.sum(a['g_m3_per_m2']*d))
            err=float(np.max(np.abs(d-a['d'])))
        assert np.isclose(val,expected[cid]['P_C_m3'],rtol=1e-10,atol=1e-9),(cid,val)
        assert err<1e-8,(cid,err)
        assert np.isclose(val,case['PC_m3'],rtol=1e-10,atol=1e-9)
        outputs.append({'case_id':cid,'P_C_recomputed_m3':val,'P_C_frozen_m3':case['PC_m3'],'Np30_m3':case['Np30_m3'],
                        'proxy_minus_Np_m3':val-case['Np30_m3'],'d_max_abs_difference':err,'linear_residual':res})
    groups={}
    for label,rows in [('main106',outputs[:106]),('bottom28',outputs[106:]),('all134',outputs)]:
        actual=sorted(rows,key=lambda r:(-r['Np30_m3'],r['case_id']))[:10]
        predicted=sorted(rows,key=lambda r:(-r['P_C_frozen_m3'],r['case_id']))[:10]
        best=float(np.mean([x['Np30_m3'] for x in actual]));selected=float(np.mean([x['Np30_m3'] for x in predicted]))
        groups[label]={'n':len(rows),'rho':float(spearmanr([x['P_C_frozen_m3'] for x in rows],[x['Np30_m3'] for x in rows]).statistic),
                       'actual_top10':[x['case_id'] for x in actual],'predicted_top10':[x['case_id'] for x in predicted],
                       'top10_hits':len({x['case_id'] for x in actual}&{x['case_id'] for x in predicted}),
                       'selected_top10_mean_m3':selected,'optimal_top10_mean_m3':best,'gap_percent':100*(1-selected/best),
                       'mean_bias_m3':float(np.mean([x['proxy_minus_Np_m3'] for x in rows])),
                       'MAE_m3':float(np.mean([abs(x['proxy_minus_Np_m3']) for x in rows]))}
    assert round(groups['main106']['rho'],3)==.858 and groups['main106']['top10_hits']==2
    assert round(groups['main106']['gap_percent'],2)==6.23
    out=ROOT/'verification/recomputed';out.mkdir(parents=True,exist_ok=True)
    with (out/'pc_case_errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(outputs[0]));w.writeheader();w.writerows(outputs)
    report={'passed':True,'scope':'Recompute saved initial linear P_C and compare the frozen ranking; no water-fracture/transport/transient-reservoir run',
            'cases':len(outputs),'production_summaries_cross_checked':2*len(outputs),'freeze_no_production_outputs_read':freeze['no_production_outputs_read'],
            'max_d_difference':max(r['d_max_abs_difference'] for r in outputs),'max_linear_residual':max(r['linear_residual'] for r in outputs),
            'groups':groups,'solver_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    (out/'analysis_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
