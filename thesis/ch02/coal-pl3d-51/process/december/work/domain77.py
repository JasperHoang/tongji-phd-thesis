from pathlib import Path as P
import sys,os
A=P(__file__).resolve().parents[1]/'solver/r3_1977'
sys.path[:0]=[str(A/'audits'),str(A)]
src=(A/'audits/expanded_motion.py').read_text('utf-8-sig').split('        except Exception as e:print')[0]
src=src.replace("['steps'][0]['source']","['steps'][int(P(run).parents[1].name[-3:])-1]['source']").replace("['steps'][-1]['actual_dt_s']","['steps'][int(P(run).parents[1].name[-3:])-1]['actual_dt_s']")
src=src.replace("for node in np.flatnonzero(p['parent_ids']==10062):","""au=decode(q/'component_authority.npz')
    for node in np.flatnonzero(np.isin(p['parent_ids'],np.intersect1d(au.parent_ids[au.spatial_nodes],p['front_cells']))):
        if p['parent_ids'][node]==16808:continue""")
src=src.replace("A=P(__file__).resolve().parents[1]","A=A")
src=src.replace('FiniteMotion=ip.InheritedPolygonMotion',"""sys.path.insert(0,str(A.parent/'r3_1977speed'))
import equivalent
equivalent.install()
if 'EXTENSION' in os.environ:
    import closest77
    closest77.install()
FiniteMotion=ip.InheritedPolygonMotion""")
src=src+"""        except Exception as e:
            print(run,parent,'failed',e)
            obj=e
            while obj:
                tb=obj.__traceback__
                while tb:
                    loc=tb.tb_frame.f_locals
                    if tb.tb_frame.f_code.co_name in ('select','choose_pair'):
                        print('features',[(k,v[0]) for k,v in loc['candidates'].items()],'valid',loc.get('valid'))
                        print(np.asarray(loc['t'],float))
                        print(np.asarray([loc['segments'][j] for j in loc['candidates']],float))
                    tb=tb.tb_next
                obj=obj.__context__
            continue
        if 'EXTENSION' in os.environ and getattr(motion,'endpoint_set',False):
            import closest77
            closest77.test(motion,oldring,rr)
        print(parent,'OK',flush=True)
"""
os.chdir(A)
exec(compile(src,'real motion check','exec'),globals())

