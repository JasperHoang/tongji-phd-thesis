"""Secondary fixed-grid planar 3D continuation. Not the native front tracker.

Do not combine with native acceptance counts. R0 elasticity, 2D frozen layer stresses,
local Newtonian flux and Carter sink are applied to the preserved grid. This branch
uses an incremental cell fracture-energy test instead of the sub-cell tip inversion.
"""
import os,sys,json,math,hashlib,time
from pathlib import Path as P
import numpy as np
from scipy.fft import rfft2,irfft2,next_fast_len
from scipy import sparse
from scipy.sparse.linalg import LinearOperator,splu,gmres
from native import W,S,V,read,write,sha
from verify import decode,asgrid
SF=P('G:/thesis_code/Fortran转Python_sr311/single_fracture')
sys.path.insert(0,str(SF))
from geology_factory import load_geology
from volume_schedule import pumped
D=read(V/'snapshot/comparison.json')['source_rows']
SEL=read(V/'snapshot/selection.json')['selected']
def find(rows,d):return next(r for r in rows if r['depth_m']==d)
def start(d,restart=None):
    r=find(D,d); item=find(SEL,d); p=P(item['source']); assert sha(p)==item['source_sha256']
    if restart is not None:
        p=P(restart["file"])
        assert sha(p)==restart['sha256']
        fr=decode(p);calc=pumped(r['config'],fr.time,r['seed_time_s'])
        assert item['added_volume_m3']<calc<3.6 and abs(calc-restart['added_m3'])<1e-9
        return r,p,fr
    if item['category']=='terminal':
        if p.parent.name=='results':
            inds=p.parents[1]/'capture/accepted_full_index.jsonl'
            idx=[json.loads(l) for l in inds.read_text('utf8').splitlines()]
            sel=min(idx,key=lambda v:abs(v['time_s']-(r['seed_time_s']+.85*(r['config']['final_time_s']-r['seed_time_s']))))
            p=P(sel['full_state']['path']);assert sha(p)==sel['full_state']['sha256']
        else:
            origin=read(P(r['source_run'])/'continuation_manifest.json')
            p=P(origin['checkpoint'])
            assert sha(p)==origin['sources_sha256'][str(p)]
            assert origin['checkpoint_time_s']>=r['config']['injection_schedule'][-1]['start_time_s']-1.e-8
    return r,p,decode(p)
def R0(x,y,hx,hy,Ep):
    return sum(np.hypot(a,b)/(a*b) for a in (hx*.5-x,hx*.5+x) for b in (hy*.5-y,hy*.5+y))*Ep/(8*np.pi)*1e-9
class Model:
    def __init__(self,d,restart=None):
        r,path,fr=start(d,restart);cfg=r['config']
        self.path=path;self.d=d;self.seed=r['seed_time_s'];self.vseed=r['seed_volume_m3']
        self.q=cfg.get('injection_schedule',[{'rate_m3_s':cfg['injection_rate_m3_s']}])[-1]['rate_m3_s']
        self.t=self.t0=fr.time
        self.v0=pumped(cfg,fr.time,self.seed) if 'injection_schedule' in cfg else self.q*(fr.time-self.seed)
        self.target=self.t+(3.6-self.v0)/self.q
        assert abs(cfg['final_time_s']-self.target)<1e-7
        self.hist=[];self.cfg=cfg;self.fr=fr;self.restart=restart
        self.nx=nx=fr.mesh.nx;self.ny=ny=fr.mesh.ny
        self.hx=hx=fr.mesh.hx;self.hy=hy=fr.mesh.hy;self.area=hx*hy
        self.xy=fr.mesh.CenterCoor;self.nn=nx*ny;self.src=int(fr.source[0]);self.mu=12*cfg['viscosity_pa_s']
        self.Ep=ep=cfg['young_modulus_pa']/(1-cfg['poisson_ratio']**2)
        fields=load_geology(cfg).vector_fields(*self.xy.T)
        self.sigma=fields['stress_pa']*1e-6
        self.CL=fields['carter_m_sqrt_s'];self.Kc=fields['toughness_pa_sqrt_m']
        # Trial extension at an adjacent dry cell. Local relaxation energy
        # (p - sigma - K w)^2/(2 K_ii) per unit area must exceed K_IC^2/E'.
        self.diag=R0(0.,0.,hx,hy,ep)
        self.T=np.sqrt(2*self.diag*1e9*self.Kc**2/ep)/1e6
        self.w=fr.w*1e3;self.p=fr.pFluid*1e-6
        self.lk=float(fr.LkOffTotal);self.grid=asgrid(fr,d)
        self.fill=self.grid['fill_fraction'].copy()
        self.arr=np.where(np.isfinite(fr.Tarrival),fr.Tarrival,fr.TarrvlZrVrtx)
        assert np.isfinite(self.arr[self.fill>0]).all()
        discrepancy=abs(self.w.sum()*self.area*1e-3+self.lk-self.vseed-self.v0)
        # Apply the published relative mass criterion to archived controls.
        # The nine restored checkpoints also meet a separate 1e-7 m³ absolute check.
        assert discrepancy/(self.vseed+self.v0)<1e-6
        if find(SEL,d)['category']!='terminal':assert discrepancy<1e-7
        self.nb=np.array([-1,1,-nx,nx]);self.bound=np.zeros(self.nn,dtype=bool)
        self.bound.reshape(ny,nx)[[0,-1],:]=True;self.bound.reshape(ny,nx)[:,[0,-1]]=True
        self.minimum=np.minimum(self.w,1.e-5);self.matcache=None
        self.contact=np.zeros(self.nn,bool); self.contact[fr.closed]=True
        self.limited=self.contact & (self.p<=1.01e-6)
        self.energy_decisions=[]
        self.oldtip=np.zeros(self.nn,bool);self.oldtip[fr.EltTip]=True
        self.arr=np.where(self.fill>0,self.arr,np.nan)
        # Two cohorts retain the age of original partial cells when the remainder opens.
        self.f0=self.fill.copy();self.arr2=np.full(self.nn,np.nan)
        self.fluxid=[]
    def elasticity(self,ids):
        # Linear convolution over the entire occupied rectangle. No far-field cutoff.
        xy=self.xy[ids];nx=self.nx
        ix=ids%nx;iy=ids//nx;ix=ix-ix.min();iy=iy-iy.min()
        sx=next_fast_len(2*int(ix.max())+1);sy=next_fast_len(2*int(iy.max())+1)
        key=sy,sx
        if self.matcache is None or self.matcache[0]!=key:
            iy0,ix0=np.ogrid[:sy,:sx]
            self.matcache=(key,rfft2(R0(np.minimum(ix0,sx-ix0)*self.hx,np.minimum(iy0,sy-iy0)*self.hy,self.hx,self.hy,self.Ep)))
        fft=self.matcache[1]
        def mv(x):
            a=np.zeros(key);a[iy,ix]=x
            return irfft2(rfft2(a)*fft,s=key)[iy,ix]
        return mv
    def step(self,dt):
        # Conductances are evaluated at the last accepted time. The full normal stress
        # field and all hydraulic pressures are solved implicitly at the new time.
        old=np.flatnonzero(self.fill>0);nx=self.nx
        if self.bound[old].any():raise ValueError('Domain reached')
        x=np.repeat(old,4);y=x+np.tile(self.nb,len(old))
        dry=(self.fill[y]==0)&(self.w[x]>1e-5)&(self.fill[x]>.999999)
        x=x[dry];y=y[dry]
        cand=np.union1d(old,y)
        tipstress=self.sigma.copy()
        tipstress[cand]+=self.elasticity(cand)(self.w[cand])
        # One supplying face per incipient cell, chosen by maximum hydraulic driving stress.
        net=self.p[x]-tipstress[y]-self.T[y]
        yes=net>0; x,y=x[yes],y[yes];order=np.argsort(-net[yes])
        new,pos=np.unique(y[order],return_index=True);parent=x[order[pos]]
        ids=np.union1d(old,new);n=len(ids)
        if self.bound[ids].any():raise ValueError('Domain reached')
        ij=np.full(self.nn,-1,dtype=int);ij[ids]=np.arange(n)
        active=np.repeat(old,2);nei=active+np.tile([1,nx],len(old));valid=self.fill[nei]>0
        i,j=ij[np.r_[active[valid],parent]],ij[np.r_[nei[valid],new]]
        w=self.w[ids];bnd=self.minimum[ids]
        sig=self.sigma[ids];cur=self.fill[ids];newborn=(cur==0)
        # Full-grid DDM uses area-averaged opening. Only old tip cells retain subcell
        # fractions; when virtual full-cell fracture is energetically feasible they fill.
        makefull=(cur>0)&(cur<1)&(w>=self.T[ids]/self.diag)&(self.p[ids]>=tipstress[ids]-1e-9)
        frac=np.where(makefull | newborn,1.,cur)
        age=np.maximum(0,self.t-np.nan_to_num(self.arr[ids],nan=self.t))
        age2=np.maximum(0,self.t-np.nan_to_num(self.arr2[ids],nan=self.t))
        f0=self.f0[ids]
        pot=4000*self.CL[ids]*(f0*dt/(np.sqrt(age+dt)+np.sqrt(age))+(frac-f0)*dt/(np.sqrt(age2+dt)+np.sqrt(age2)))
        pot[newborn]=0 # explicit zero exposure in dry cells until their first recorded opening
        width=w # mm, whole-cell average
        dist=np.where(abs(ids[i]-ids[j])==1,self.hx,self.hy)
        cond=dt*((width[i]+width[j])*.5)**3/(self.mu*dist**2)
        # Sparse symmetric finite-volume operator. Newly opened cells have one inlet.
        D=sparse.coo_matrix((np.r_[cond,cond,-cond,-cond],(np.r_[i,j,i,j],np.r_[i,j,j,i])),shape=(n,n)).tocsr()
        q=np.zeros(n);q[ij[self.src]]=dt*1000*self.q/self.area
        C=self.elasticity(ids);pold=sig+C(w)
        # Nearest-neighbor kernel is a preconditioner only. Every residual uses full R0.
        sy,sx=np.mgrid[-1:2,-1:2];rhs=(ids[:,None]+(sx+nx*sy).ravel()).ravel()
        targ=ij[rhs];mask=targ>=0
        H=sparse.csr_matrix((np.tile(R0(sx*self.hx,sy*self.hy,self.hx,self.hy,self.Ep).ravel(),n)[mask],
           (np.repeat(np.arange(n),9)[mask],targ[mask])),shape=(n,n))
        lock=self.contact[ids].copy();lim=self.limited[ids].copy()
        Pmin=1.e-6; seen=set(); active_it=0
        for it in range(35):
            code=(np.packbits(lock).tobytes(),np.packbits(lim).tobytes())
            if code in seen:raise ArithmeticError('contact set cycle')
            seen.add(code);active_it+=1
            free=~lock;pres=lock&~lim
            fixed=np.where(lock,bnd-w,0.)
            base=pold+C(fixed)
            base[lim]=Pmin
            rr=q-pot-fixed-D@base
            rr[lim]=0
            F=sparse.diags(free.astype(float));L=sparse.diags(lim.astype(float))
            Pm=sparse.diags(pres.astype(float));maskP=sparse.diags((~lim).astype(float))
            M=F+L+maskP@D@(F@H@F+Pm)
            scale=np.maximum(np.abs(M.diagonal()),1e-30)
            if np.any((scale<1e-22)&pres):
                # Completely isolated dry contact has zero mobility and no fluid available.
                iso=(scale<1e-22)&pres
                lim[iso]=True;continue
            lu=splu((sparse.diags(1/scale)@M).tocsc(),permc_spec='COLAMD')
            def mv(v):
                s=D@(C(free*v)*free+pres*v)
                s[lim]=0
                return (s+(free|lim)*v)/scale
            A=LinearOperator((n,n),matvec=mv,dtype=np.float64)
            pc=LinearOperator((n,n),matvec=lu.solve,dtype=np.float64)
            delta,status=gmres(A,rr/scale,M=pc,atol=5e-13,rtol=1e-12,restart=35,maxiter=5)
            if status or not np.all(np.isfinite(delta)):raise ArithmeticError('GMRES did not converge')
            wn=w+np.where(lock,0.,delta);wn[lock]=bnd[lock]
            elast=sig+C(wn)
            pn=np.where(lock,base+np.where(pres,delta,0.),elast)
            available=w+q-wn-D@pn
            # Solve both hydraulic and mechanical complementarity. No pressure clipping.
            tolock=(wn<bnd)&free
            release=(pn>elast+2e-9)&lock
            addlimit=pres&(pn<Pmin)
            rmlimit=lim&(available>pot+1e-11)
            if np.any(tolock|release|addlimit|rmlimit):
                lock=(lock|tolock)&~release;lim=(lim|addlimit)&lock&~rmlimit;continue
            leak=np.where(lim,available,pot)
            break
        else:raise ArithmeticError('active set did not settle')
        if (pn<0).any() or leak.min()<-1.e-10 or wn.min()<0:raise ArithmeticError('negative pressure, sink, or aperture')
        # Cells whose supply fails the unilateral contact test remain dry.
        admitted=newborn&(wn>0)
        frac[newborn&~admitted]=0
        actual=leak.sum()*self.area*1.e-3
        v=wn.sum()*self.area*1e-3
        added=self.v0+(self.t+dt-self.t0)*self.q
        mass=abs(v+self.lk+actual-self.vseed-added)/(self.vseed+added)
        flux=cond*(pn[i]-pn[j])
        rr=wn-w-q+leak+np.bincount(i,flux,minlength=n)-np.bincount(j,flux,minlength=n)
        res=max(abs(rr))*self.area*1e-3
        if res>1.e-9 or mass>1.e-6:raise ArithmeticError(f'conservation {res} {mass}')
        if (self.fill[ids]>frac+1e-10).any():raise ArithmeticError('recession')
        self.arr2[ids[admitted]]=self.t+dt
        self.arr2[ids[makefull]]=self.t
        self.arr[ids[admitted]]=self.t+dt
        self.contact[ids]=lock & ~newborn;self.limited[ids]=lim & ~newborn
        self.w[ids]=wn;self.p[ids]=pn;self.fill[ids]=frac
        self.minimum[ids]=np.minimum(1.e-5,np.maximum(bnd,wn))
        self.lk+=actual;self.t+=dt
        if getattr(self,'trajectory',None) is not None:
            self.trajectory.append((ids,wn,pn,frac,leak,pot,lock,lim,i,j,flux))
        self.hist.append(dict(raw_time_s=self.t,dt_s=dt,pumped_m3=added,volume_m3=v,leakoff_m3=self.lk,carter_step_m3=actual,
           potential_step_m3=pot.sum()*self.area*1e-3,minimum_pressure_pa=pn[frac>0].min()*1e6,pressure_limited=int(lim.sum()),
           new_cells=int(admitted.sum()),area_m2=frac.sum()*self.area,max_width_mm=wn.max(),balance_rel=mass,
           max_cell_residual_m3=res,active_solves=active_it,closed=int(lock.sum()),max_contact_excess_pa=float(np.max(pn-elast)*1e6)))
    def run(self,n,out):
        t0=time.perf_counter();dt=(self.target-self.t)/n
        out.mkdir(exist_ok=False,parents=True)
        self.trajectory=[] if self.restart and n>=256 else None
        write(out/'input.json',dict(root_state=str(self.path),root_sha256=sha(self.path),params=self.cfg,rate_m3_s=self.q,v0=self.v0,time0=self.t,target=self.target,n=n,
             scheme='Supplemental cell-based Griffith PL3D. Distinct from the native subcell moving front.',script_sha256=sha(P(__file__))))
        with (out/'steps.jsonl').open('w',encoding='utf8') as f:
            for k in range(n):
                self.step(dt if k<n-1 else self.target-self.t)
                f.write(json.dumps(self.hist[-1])+'\n');f.flush()
                if k in (0,n-1) or (k+1)%20==0:
                    print(self.d,k+1,round(self.t,5),round(self.hist[-1]['area_m2'],2),round(self.w.max(),3),round(time.perf_counter()-t0,1),flush=True)
        if self.trajectory:
            offsets=np.cumsum([0]+[len(row[0]) for row in self.trajectory])
            eoffsets=np.cumsum([0]+[len(row[-1]) for row in self.trajectory])
            arrays={name:np.concatenate([r[j] for r in self.trajectory]) for j,name in enumerate(
                ('ids','width_mm','pressure_mpa','fill','sink_mm','carter_mm','contact','limited','edge0','edge1','flux_mm'))}
            np.savez_compressed(out/'trajectory.npz',offsets=offsets,edge_offsets=eoffsets,**arrays)
        self.export(out)
    def export(self,out):
        import shapely as sh
        from shapely.geometry import Polygon
        from fracture_geometry import front_components
        state=self.grid.copy();fr=self.fr
        source=sh.union_all([Polygon(x) for x in front_components(state['front_segments_m'])])
        changed=np.flatnonzero((self.fill>self.f0)&(self.fill==1))
        if len(changed):
            x,y=self.xy[changed].T;z=self.d-y
            boxes=sh.box(x-self.hx/2,z-self.hy/2,x+self.hx/2,z+self.hy/2)
            poly=sh.union(source,sh.union_all(boxes))
        else:poly=source
        print('GEOM',poly.geom_type,poly.is_valid,poly.area,self.fill.sum()*self.area,sh.get_num_interior_rings(poly))
        assert abs(poly.area-self.fill.sum()*self.area)<1e-5
        coords=[np.asarray(ring.coords) for p in sh.get_parts(poly) for ring in [p.exterior,*p.interiors]]
        front=np.vstack([np.c_[ring[:-1],ring[1:]] for ring in coords])
        state.update(time_s=self.t,fill_fraction=self.fill,active=self.fill>0,aperture_m=self.w*1e-3,
            net_pressure_pa=(self.p-self.sigma)*1e6,fluid_pressure_pa=self.p*1e6,front_segments_m=front,
            total_leakoff_m3=self.lk,arrival_time_s=self.arr,secondary_arrival_time_s=self.arr2,
            calculation_method='Supplemental cell-based Griffith PL3D')
        np.savez_compressed(out/'field.npz',**state)
        assert abs(self.hist[-1]['pumped_m3']-3.6)<1e-9
        write(out/'checks.json',dict(depth=self.d,final=self.hist[-1],max_mass_rel=max(q['balance_rel'] for q in self.hist),
          max_cell_residual_m3=max(q['max_cell_residual_m3'] for q in self.hist),min_p_pa=min(q['minimum_pressure_pa'] for q in self.hist),
          geometry_area_m2=poly.area,geometry_holes=int(sh.get_num_interior_rings(poly)),field_sha256=sha(out/'field.npz'),wall_steps=len(self.hist)))
if __name__=='__main__':
    d=int(sys.argv[1]); n=int(sys.argv[2]); label=sys.argv[3]
    pin=W/'supplement'/label/'parents.json'
    Model(d,read(pin)[str(d)] if pin.is_file() else None).run(n,W/'supplement'/label/('z'+str(d)))

