"""Independent checks of the exported tables and the four figures. No source archives required."""
from pathlib import Path
import csv,json,hashlib,xml.etree.ElementTree as ET
import numpy as np
from scipy.stats import spearmanr
from PIL import Image
H=Path(__file__).resolve().parent
def table(name):
    with (H/name).open('r',encoding='utf-8-sig') as s:return list(csv.DictReader(s))
def array(rows,key):return np.array([float(x[key]) for x in rows])
def check(a,b,t=1e-9):np.testing.assert_allclose(a,b,atol=t,rtol=0)
def verify():
    cases=table('positions_134.csv');layers=table('layer_area.csv')
    assert [r['case'] for r in cases]==[f'u{j:03d}' for j in range(134)]
    assert len(layers)==2459
    assert [r['group'] for r in cases]==['Primary']*106+['Basal']*28
    a=array(cases,'Af_m2');g=array(cases,'gbar_m3_m2');eta=array(cases,'eta_d')
    scores=array(cases,'PC_m3');prod=array(cases,'Np30_m3')
    check(a*g*eta,scores,1e-12)
    check(prod/array(cases,'Nh30_m3'),array(cases,'eta_C'))
    check(array(cases,'residual_inf_m3')/array(cases,'rhs_inf_m3'),array(cases,'relative_residual'),1e-25)
    assert np.max(array(cases,'relative_residual'))<1e-9
    assert np.min(array(cases,'d_min'))>=0 and np.max(array(cases,'d_max'))<=1.
    for r in cases:
        t=[x for x in layers if x['case']==r['case']]
        values=np.array([array(t,k) for k in ('A_m2','Ap_m2','Ad_m2')])
        check(values.sum(1),[float(r[k]) for k in ('Af_m2','Ap_m2','Ad_m2')])
        check(values@array(t,'g_K_m3_m2'),[float(r[k]) for k in ('Pall_m3','Pp_m3','PC_m3')])
        check(values@array(t,'class_I_II')/values.sum(1),[float(r[k]) for k in
            ('I_II_contact_fraction','I_II_support_fraction','I_II_d_area_fraction')])
    check([spearmanr(x[:106],prod[:106]).statistic for x in (a,g,eta,scores)],[-.55610137059,.67318437161,-.34307378391,.85789354359])
    starts=[r for r in cases if int(r['injection_I_II'])]
    assert len(starts)==53 and sum(array(starts,'centroid_I_II'))==7 and sum(array(starts,'peak_I_II'))==0
    beds=table('adjacent_beds.csv')
    assert sum(array(beds,'contrast_upper_MPa')>0)+sum(array(beds,'contrast_lower_MPa')>0)==16
    groups=table('stratigraphy.csv')[:92]
    check(spearmanr(array(groups,'closure_MPa'),array(groups,'g_K_m3_m2')).statistic,.59292881032011)
    profile=table('reference_centers.csv')
    contact=table('reference_contact.csv');lb=table('reference_budgets.csv')
    assert len(profile)==278 and len(contact)==70
    for r in contact:
        entries=[q for q in lb if (q['center_u_m'],q['height_m'])==(r['center_u_m'],r['height_m'])]
        z=array(entries,'contact_m2');frac=array(entries,'depletion_share')
        check(z.sum(),30*int(r['height_m']));check(1-sum(frac[z>0]),float(r['depletion_without_contact_fraction']))
    check(np.median(array(contact,'depletion_without_contact_fraction').reshape(35,2),axis=0),[.5402945763,.3750981403])
    check(spearmanr(*array(contact,'g30_m3_m2').reshape(35,2).T).statistic,.8847016057678976)
    ratios=table('reference_layer_ratios.csv')
    for p in table('reference_comparisons.csv'):
        t=[x for x in ratios if all(x[k]==p[k] for k in ('length_m','height_m','days'))]
        assert len(t)==95
        check(np.median(array(t,'g_K_m3_m2')/array(t,'matched_reference_m3_m2')),float(p['median_layer_ratio']))
    figures={}
    for n in [2,5,7,8]:
        png=H.parent/'figures'/f'Fig{n}.png'
        svg=png.with_suffix('.svg')
        with Image.open(png) as img:
            img.load()
            check(img.info.get('dpi'),[600.,600.],.02)
            assert abs(img.width-180/25.4*600)<1.1
            wd,ht=img.size
        root=ET.parse(svg).getroot()
        words=' '.join(root.itertext())
        assert 'Arial' in svg.read_text('utf-8') and '(a)' in words
        x,y,w,h=map(float,root.attrib['viewBox'].split())
        assert abs(wd-w/72*600)<1.1 and abs(ht-h/72*600)<1.1
        figures[n]=dict(pixels=[wd,ht],dpi=600,
            **{f.suffix[1:]+'_SHA256':hashlib.sha256(f.read_bytes()).hexdigest() for f in (png,svg)})
    (H/'checks.json').write_text(json.dumps(dict(n_positions=134,n_position_layers=len(layers),
        n_profile_centers=len(profile),n_reference_budgets=len(contact),figures=figures),indent=2)+'\n',encoding='utf-8')
    print('Verified',len(cases),'positions,',len(layers),'layer entries,',len(profile),'reference records,',len(contact),'budgets and',len(figures),'image pairs.')
if __name__=='__main__':verify()
