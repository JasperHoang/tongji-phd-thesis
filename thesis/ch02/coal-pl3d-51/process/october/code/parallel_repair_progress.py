"""Read worker-owned repair notes for the existing injection details document."""
from pathlib import Path
import json
from injection_recovery_tracking import recovery_groups

def read_progress(root: Path) -> dict:
    sources=[root/'verification/parallel_repair_progress.json']
    sources += [root/f'a{n}/repair_status.json' for n in recovery_groups(root)]
    records=[];errors=[]
    for path in sources:
        if not path.exists():continue
        try:
            data=json.loads(path.read_text(encoding='utf-8-sig'))
            for row in data.get('issues',[]):
                records.append(dict(row,updated_utc=data.get('updated_utc',''),source=str(path)))
        except (OSError,ValueError) as error:
            errors.append({'source':str(path),'error':str(error)})
    return {'issues':records,'read_errors':errors}

def markdown(progress: dict) -> list[str]:
    def cell(value):return str(value).replace('|','／').replace('\n','；')
    lines=['','## 数值问题与并行处理进展','',
           '本节随排查记录自动更新。单步核验通过不等于整例完成；只有达到新增3.6 m³并通过终点验收才计入上表“已验收”。数值回滚已撤销的步不累计。','',
           '|深度/m|问题|正在进行的处理|处理状态|已确认结果|记录时间（UTC）|',
           '|---|---|---|---|---|---|']
    for row in progress['issues']:
        values=[', '.join(str(x) for x in row.get('depths_m',[])),row.get('problem',''),row.get('action',''),
                row.get('status',''),row.get('result',''),row.get('updated_utc','')]
        lines.append('| '+' | '.join(map(cell,values))+' |')
    if progress['read_errors']:
        lines+=['','个别排查记录暂时无法读取，将在下一轮重试；不影响已核实的注液记录。']
    return lines
