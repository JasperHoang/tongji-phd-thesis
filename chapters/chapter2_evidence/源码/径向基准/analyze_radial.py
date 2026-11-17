from pathlib import Path
import ast,json,types
import numpy as np,pandas as pd
from numpy.polynomial.legendre import leggauss
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[2]
src=PROJECT/'single_fracture/vendor/PyFrac-1d405d09cf41c59bb652df7f35ec2f5d276bc9c5/pyfrac/HF_reference_solutions.py'
tree=ast.parse(src.read_text('utf-8'));funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['M_vertex_solution','K_vertex_solution']]
ns={'np':np};exec(compile(ast.Module(body=funcs,type_ignores=[]),str(src),'exec'),ns)

def analytic(reg,cc,cfg,t):
 mesh=types.SimpleNamespace(CenterCoor=cc,NumberOfElts=len(cc))
 E=cfg['young_modulus_pa']/(1-cfg['poisson_ratio']**2);Q=cfg['injection_rate_m3_s']
 if reg=='M':return ns['M_vertex_solution'](E,Q,12*cfg['viscosity_pa_s'],mesh,[0,0],t=t,required='010100')
 return ns['K_vertex_solution'](np.sqrt(32/np.pi)*cfg['layers'][0]['toughness_pa_sqrt_m'],E,Q,mesh,[0,0],t=t,required='010100')

def averaged(reg,cc,hx,hy,cfg,t,nq=12):
 a,b=leggauss(nq);w=np.zeros(len(cc))
 for ix,wx in zip(a,b):
  for iy,wy in zip(a,b):w+=wx*wy/4*analytic(reg,cc+np.array([ix*hx/2,iy*hy/2]),cfg,t)[3]
 return w

def main():
 rows=[]
 for reg in ['M','K']:
  for n in [41,61]:
   p=HERE/f'runs/radial_{reg}_{n}/result';s=json.loads((p/'summary.json').read_text('utf-8'));cfg=s['config']
   if reg=='K':
    s['seed_note']='K radial seed; injection and balance measured from the prescribed seed.'
    s['initialization']='Prescribed K radial seed; actual initialization overridden by run_radial.py, not a simulated injection history before the seed.'
    (p/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
   for t in [8,16,30]:
    z=np.load(p/f'state_{t:09.3f}s.npz');cc=np.c_[z['x_m'],z['depth_m']-4000];hx=float(z['hx_m']);hy=float(z['hy_m'])
    w=z['aperture_m'];Rref=analytic(reg,cc,cfg,t)[1];wr=averaged(reg,cc,hx,hy,cfg,t)
    wr8=averaged(reg,cc,hx,hy,cfg,t,8)
    area=float(np.sum(z['fill_fraction'])*hx*hy);R=np.sqrt(area/np.pi)
    V=float(w.sum()*hx*hy);Vexp=s['seed_volume_m3']+cfg['injection_rate_m3_s']*(t-s['seed_time_s'])
    teff=Vexp/cfg['injection_rate_m3_s'];wreff=averaged(reg,cc,hx,hy,cfg,teff)
    rows.append({'regime':reg,'n':n,'h_m':hx,'t_s':t,'R_m':R,'R_reference_m':Rref,'radius_error_pct':100*abs(R/Rref-1),'width_L2_error_pct':100*np.linalg.norm(w-wr)/np.linalg.norm(wr),'width_L2_massmatched_pct':100*np.linalg.norm(w-wreff)/np.linalg.norm(wreff),'quadrature_8_12_L2_pct':100*np.linalg.norm(wr8-wr)/np.linalg.norm(wr),'mass_error':abs(V/Vexp-1),'nominal_Qt_error_pct':100*(V/(cfg['injection_rate_m3_s']*t)-1),'seed_time_s':s['seed_time_s'],'seed_volume_m3':s['seed_volume_m3'],'max_mass_error':s['max_mass_relative_error'],'successful_time_steps':s['successful_time_steps'],'wall_s':s['wall_time_s']})
 d=pd.DataFrame(rows);d.to_csv(HERE/'data/radial_validation.csv',index=False,encoding='utf-8-sig');print(d[d.t_s==30].to_string(index=False))
if __name__=='__main__':main()
