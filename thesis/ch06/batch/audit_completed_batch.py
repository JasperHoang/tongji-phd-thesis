"""Audit final case coverage, frozen inputs, source provenance and accepted reports."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime,timezone

BATCH=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    manifest=read(BATCH/'batch_manifest.json')
    status=read(BATCH/'batch_status.json')
    assert len(status['cases'])==24
    expected={(contrast,angle) for contrast in (-5,0,5,10) for angle in (0,15,30,45,60,75)}
    assert {(c['contrast_MPa'],c['angle_deg']) for c in status['cases']}==expected
    originals={c['case_id']:c for c in manifest['cases']}
    root=BATCH.parent.parent
    for name,sha in manifest['core_sha256'].items():
        assert digest(root/name)==sha, f'Main V6 source changed: {name}'
        assert digest(BATCH/'runtime/core'/name)==sha
    records=[]
    for case in sorted(status['cases'],key=lambda c:(c['contrast_MPa'],c['angle_deg'])):
        origin=originals[case['case_id']]
        for relative,sha in origin['source_sha256'].items():
            for key in ('original_directory','frozen_directory'):
                assert digest(Path(origin[key])/relative)==sha, f'{case["case_id"]}: {key}/{relative}'
        if case['status']!='verified':
            assert args.allow_partial, f'Case not verified: {case["case_id"]}'
            continue
        output=Path(case['output_directory'])
        settings=read(output/'settings.json')
        summary=read(output/'summary.json')
        verification=read(Path(case['verification_file']))
        assert summary['completed'] and summary['accepted_time_days']==365.
        assert summary['source_files_unchanged']
        assert verification['passed'] and not verification['partial']
        assert verification['checked_days']==[0,30,90,180,365]
        assert settings['config_sha256']==origin['source_sha256']['config/layers.json']
        assert settings['mesh_sha256']==origin['source_sha256']['data/mesh_v6.npz']
        assert settings['config']==read(Path(origin['frozen_directory'])/'config/layers.json')
        assert settings['end_day']==365.
        assert len(settings['WI_per_fracture_m3'])==5
        assert all(value==1e-12 for value in settings['WI_per_fracture_m3'])
        controls=settings['time_controls']
        assert controls['mass_tol']==1e-10 and controls['mechanics_tol']==1e-9 and controls['nonlinear_tol']==1e-8
        runtime=BATCH/case.get('runtime_name','runtime')
        actual={p.name:digest(p) for p in sorted((runtime/'core').glob('*.py'))}
        assert actual==settings['source_sha256']
        assert digest(runtime/'compute.py')==settings['driver_sha256']
        for day in (0,2,30,90,180,365):
            assert (output/f'state_day_{day:03d}.npz').is_file()
        assert summary['maximum_local_mass_residual']<=1e-10
        last=verification['states'][-1]
        assert last['day']==365 and last['independently_recomputed_final_local_mass_residual']<=1e-10
        assert last['start_of_step_aperture_identically_preserved']
        volume=summary['cumulative_produced_local_volume_m3_water_oil']
        records.append(dict(case_id=case['case_id'],contrast_MPa=case['contrast_MPa'],angle_deg=case['angle_deg'],
                            runtime=runtime.name,output=str(output),verified_days=verification['checked_days'],
                            accepted_steps=summary['accepted_steps'],cutbacks=summary['cutbacks'],
                            maximum_local_mass_residual=summary['maximum_local_mass_residual'],
                            final_independent_mass_residual=last['independently_recomputed_final_local_mass_residual'],
                            max_readback_mechanical_residual=max(s['mechanical_residual'] for s in verification['states']),
                            max_readback_stress_error_Pa=max(s['independent_stress_max_error_Pa'] for s in verification['states']),
                            max_global_mass_relative_error=max(abs(value) for s in verification['states'] for value in s['global_mass_relative_error_water_oil']),
                            cumulative_local_water_m3=volume[0],cumulative_local_oil_m3=volume[1],
                            verification_file=case['verification_file']))
    complete=len(records)==24
    if not args.allow_partial:
        assert status['status']=='completed' and complete
    result=dict(passed=True,complete=complete,verified_cases=len(records),total_cases=24,
                audited_utc=datetime.now(timezone.utc).isoformat(),
                all24_original_and_frozen_inputs_unchanged=True,original_v6_core_unchanged=True,
                original_core_files_checked=len(manifest['core_sha256']),
                input_files_checked=2*sum(len(c['source_sha256']) for c in manifest['cases']),
                case_source_and_driver_hashes_checked=True,cases=records)
    output=BATCH/('final_batch_audit.json' if complete else 'partial_batch_audit.json')
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    if complete:
        worst_mass=max(r['maximum_local_mass_residual'] for r in records)
        worst_final=max(r['final_independent_mass_residual'] for r in records)
        worst_stress=max(r['max_readback_stress_error_Pa'] for r in records)
        text=['# V6 sensitivity batch completion report','',
              '24组模型全部完成365天生产计算，并通过第0、30、90、180、365天保存状态的独立回读校验。另保存第2天检查点及每组最终可恢复状态。',
              '',f"审计时间（UTC）：{result['audited_utc']}。覆盖4种层间应力差×6个角度，共24种唯一工况。",'',
              f'已复核全部原始和冻结输入的192个文件指纹，以及V6主目录22个核心文件；均与启动前一致。每组运行副本的核心源码与驱动指纹也与其保存记录一致。',
              '',f'所有接受步最大局部质量残差为{worst_mass:.6e}，低于原限值1e-10；末步独立重算的最大局部残差为{worst_final:.6e}。保存应力与独立应力重算的最大差为{worst_stress:.6g} Pa。',
              '', '## 问题处理与适用范围','',
              '−5MPa／15°的极小单元采用等价WI辅助流量表示；−5MPa／60°采用保留正压力的迭代步幅限制。+10MPa／60°、75°的初态回读改为核对实际保存基准，再独立重算各时点物理量。均未改动网格、物理参数或生产验收容差。失败尝试和原日志保留。详见[问题检查](batch_issue_review.md)和[数值精度说明](numerical_precision_note.md)。',
              '', '## 各组全年计算结果','',
              '下表体积为模型保存的当地压力条件下累计产出体积，单位m³，不能标为地面标准体积。全年结果并非现场历史拟合验证。',
              '', '| 应力差/MPa | 角度/° | 接受步数 | 回退次数 | 累计水/m³ | 累计油/m³ | 状态 |',
              '|---:|---:|---:|---:|---:|---:|---|']
        for record in records:
            text.append(f"| {record['contrast_MPa']} | {record['angle_deg']} | {record['accepted_steps']} | {record['cutbacks']} | {record['cumulative_local_water_m3']:.6f} | {record['cumulative_local_oil_m3']:.6f} | 365天，校验通过 |")
        text += ['', '## 结果入口','',
                 '- [全年结果汇总](results_summary.csv)',
                 '- [完整物理参数](physical_parameters.md)',
                 '- [逐组最终审计与文件路径](final_batch_audit.json)',
                 '- [逐组计算状态](batch_status.md)','',
                 '完整压力、位移、含水饱和度、裂缝缝宽、渗透率、导流能力、总应力及两种水平主应力保存在各组已验收attempt目录的NPZ检查点中。每组的summary.json、settings.json及readback_verification.json保留统计、参数与验证证据。']
        (BATCH/'completion_report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps({key:value for key,value in result.items() if key!='cases'},ensure_ascii=False))


if __name__=='__main__':
    main()
