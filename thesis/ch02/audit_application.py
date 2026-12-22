"""Recompute the application comparisons against the accepted v16 histories."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
PUB = ROOT / '_发布打包/第二三章_GitHub_20261118/repository'
RAW = PUB / 'data/leakoff_120s'
STUDY = ROOT / '_模拟计算/B106v16'
TABLES = PUB / 'v16/tables'
OUT = WORK / '应用复核'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(STUDY))
from study_accounting import accepted_pauses


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def bounds(values):
    return list(map(float, (np.min(values), np.max(values))))


def main():
    atlas = pd.read_csv(PUB / 'atlas/tables/134位置论文统计.csv').set_index('case_id')
    compare = pd.read_csv(TABLES / 'compare_numerical.csv')
    pairs = pd.read_csv(TABLES / 'paired_terminal.csv')
    replay = pd.read_csv(TABLES / 'from_seed_vs_original.csv')
    layers = pd.read_csv(TABLES / 'layer_contact_differences.csv')
    frozen = pd.read_csv(RAW / 'predictions/P_C_frozen_ranking.csv').set_index('case_id')
    assert len(atlas) == len(frozen) == 134
    assert np.allclose(atlas.PC_m3, frozen.loc[atlas.index, 'P_C_m3'])
    for case, row in atlas.iterrows():
        hyd = RAW / 'hydraulic' / case
        cert = read(hyd / 'hydraulic_acceptance.json')
        assert cert['passed'] and cert['time_s'] == 120
        for k, v in [('max_global_mass_relative_error','accepted_global_balance_max'),
                     ('min_fluid_pressure_pa','accepted_fluid_pressure_min_Pa'),
                     ('max_local_L1_residual_over_injected_step_volume','accepted_local_L1_relative_max')]:
            np.testing.assert_allclose(cert[k], row[v], atol=1e-12)
        ts = pd.read_csv(RAW / 'productivity' / (case + '_s1_actual') / 'timeseries.csv')
        assert abs(ts.iloc[-1].t_day-30) < 1e-8 and abs(ts.iloc[-1].Np_sc_m3-row.Np30_m3) < 1e-7
    result = {}
    mask_long, mask_boundary = atlas.pause_s.gt(60), atlas.boundary_limited
    masks = {'134':atlas.MD_m.notna(), '106':atlas.u_m.le(105),
             '去长时':~mask_long, '去边界':~mask_boundary,
             '去两类':~(mask_long | mask_boundary),
             '储层去长时':atlas.u_m.le(105)&~mask_long,
             '储层去边界':atlas.u_m.le(105)&~mask_boundary,
             '储层去两类':atlas.u_m.le(105)&~(mask_long | mask_boundary)}
    cohort = []
    status = np.select([mask_long, mask_boundary, atlas.method.eq('original')],
                       ['长时暂缓', '边界暂缓', '常规求解'], default='其他续算')
    atlas['水力状态'] = status
    atlas['产前指标档位'] = ''
    reservoir = atlas.loc[masks['106']]
    for fraction, label in [(0.25, '前25%'), (0.10, '前10%')]:
        top = reservoir.nlargest(int(np.ceil(len(reservoir)*fraction)), 'PC_m3').index
        atlas.loc[top,'产前指标档位'] = label
    for key, mask in masks.items():
        sub = atlas.loc[mask]
        m = int(np.ceil(len(sub)*.1))
        predicted = sub.nlargest(10, 'PC_m3')
        actual = sub.nlargest(10, 'Np30_m3')
        cohort.append(dict(样本=key,位置数=len(sub),秩相关=float(spearmanr(sub.PC_m3,sub.Np30_m3).statistic),
                           前十重合=len(set(predicted.index)&set(actual.index)),前百分之十位置数=m,
                           前百分之十档重合=len(set(sub.nlargest(m,'PC_m3').index)&set(sub.nlargest(m,'Np30_m3').index))))
    pd.DataFrame(cohort).to_csv(OUT/'筛除暂缓与前列档位.csv',index=False,encoding='utf-8-sig')
    atlas[['MD_m','PC_m3','Np30_m3','水力状态','产前指标档位','pause_s']].sort_values('PC_m3',ascending=False).to_csv(
        OUT/'134位置状态及筛选.csv',encoding='utf-8-sig')
    result['原始134个'] = dict(达到120秒=len(atlas),最长=float(atlas.pause_s.max()),
        常规=int(atlas.method.eq('original').sum()),存在暂缓=int(atlas.pause_s.gt(0).sum()),
        超过60秒=int(mask_long.sum()),同时有长暂缓和边界=int((mask_long & mask_boundary).sum()),
        记录暂缓全体四分位=atlas.pause_s.quantile([.25,.5,.75]).tolist(),
        记录暂缓阳性四分位=atlas.loc[atlas.pause_s.gt(0),'pause_s'].quantile([.25,.5,.75]).tolist(),
        最小绝对压力MPa=float(atlas.accepted_fluid_pressure_min_Pa.min()/1e6),
        终态最大整体误差=float(atlas.fluid_balance_rel.max()),接受历史最大整体误差=float(atlas.accepted_global_balance_max.max()),
        最大局部残差比=float(atlas.accepted_local_L1_relative_max.max()),筛除结果=cohort)
    summary = []
    terminal = compare.loc[compare.time_s.eq(120)].copy()
    def measurements(g,p):
        g=g.set_index('case').loc[p.index]
        area=(g.var_area_m2-g.ref_area_m2)/g.ref_area_m2
        vol=(g.var_volume_m3-g.ref_volume_m3)/g.ref_volume_m3
        yield_change=p.var_Np30_m3/p.ref_Np30_m3-1
        pc=p.var_P_C_m3/p.ref_P_C_m3-1
        check=(area.abs().le(.05)&g.layer_L1_rel.le(.10)&vol.abs().le(.03)&
               g.front_mean_dist_m.le(1)&p.ref_shape.eq(p.var_shape))
        assert (check == g.numerical_pass).all()
        return dict(面积绝对百分比=bounds(100*area.abs()),面积有符号百分比=bounds(100*area),
                    逐层百分比=bounds(100*g.layer_L1_rel),缝内液量绝对百分比=bounds(100*vol.abs()),
                    前缘均距米=bounds(g.front_mean_dist_m),产前有符号百分比=bounds(pc*100),
                    产量有符号百分比=bounds(yield_change*100),判据通过=check.loc[check].index.tolist(),
                    形态和主体层一致=int((p.ref_shape.eq(p.var_shape)&p.ref_body_K.eq(p.var_body_K)).sum()))
    for study in terminal.study.unique():
        g=terminal.loc[terminal.study.eq(study)]
        p=pairs.loc[pairs.study.eq(study)].set_index('case')
        summary.append(dict(组别=study,个数=len(p),**measurements(g,p)))
    ref_change = replay.ref_PC/replay.historic_PC-1
    out_change = replay.ref_Np30/replay.historic_Np30-1
    result['末态配对'] = summary
    result['从种子重算'] = dict(面积绝对百分比=bounds(replay.area_rel.abs()*100),
       逐层百分比=bounds(replay.layer_L1_rel*100),缝内液量绝对百分比=bounds(abs(replay.ref_volume/replay.historic_volume-1)*100),
       产前有符号百分比=bounds(ref_change*100),产量有符号百分比=bounds(out_change*100),
       面积差小于等于0点9百分比=int(replay.area_rel.abs().le(.009).sum()))
    cases=['u072','u075']
    inspect=layers.loc[layers.time_s.eq(120)&layers.case.isin(cases)&layers.study.str.startswith(('S1','S2'))].copy()
    inspect['abs_delta']=inspect.delta_m2.abs()
    inspect=inspect.sort_values('abs_delta',ascending=False).groupby(['case','study']).head(4)
    inspect.to_csv(OUT/'负差额主要层位.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame.from_records([dict(位置=c,组别=s,基准下前缘测深=a,变体下前缘测深=b,下前缘上移米=a-b) for
        c,s,a,b in pairs.loc[pairs.case.isin(cases)&pairs.study.str.startswith(('S1','S2')),
        ['case','study','ref_bottom_front_MD_m','var_bottom_front_MD_m']].itertuples(index=False,name=None)]).to_csv(
            OUT/'下前缘测深.csv',index=False,encoding='utf-8-sig')
    domains=[]
    for case in ('u094','u100','u101'):
        for study,tail in [('_ref','ref'),('S3_domain_down20','var')]:
            d=STUDY/'studies/runs'/study/(case+'_'+tail)
            with np.load(d/'state_00120.000s.npz',allow_pickle=False) as z:
                ny=int(z['ny']); base_y=float(z['depth_m'].max()); spacing=float(z['hy_m'])
            ac=accepted_pauses(d)
            domains.append(dict(case=case,study=study,网格行数=ny,最深网格中心模型坐标_m=base_y,
                下缘模型坐标_m=base_y+spacing/2,边界暂缓步=ac['boundary']['steps'],边界暂缓秒=ac['boundary']['seconds'],
                暂缓并集秒=ac['all_pauses']['seconds']))
    pd.DataFrame(domains).to_csv(OUT/'扩域网格及暂缓.csv',index=False,encoding='utf-8-sig')
    result['扩域'] = domains
    (OUT/'应用复算.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
