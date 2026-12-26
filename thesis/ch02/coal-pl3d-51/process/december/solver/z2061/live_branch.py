"""Read a fully committed live output with exact native index, accepted journal and supply chain."""
from run2061 import *
setup()
import shutil,csv
from track2061 import track,lines
def snapshot(names):
    checked=track(names)
    last=checked['last'];parent=D/last['branch']
    assert parent==D/names[-1] and last['remaining_m3']>1e-10
    source=Path(json.loads((parent/'continuation_manifest.json').read_text('utf8'))['source'])
    checkpoint=Path(last['file'])
    branch=D/('cut_'+parent.name+'_'+checkpoint.stem)
    assert sha(checkpoint)==last['sha256']
    if (branch/'lineage.json').exists():
        assert sha(branch/PARENT)==last['sha256']
        return branch
    branch.mkdir()
    files={}
    def cp(src,dest):
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
        assert sha(dest)==sha(src)
        files[str(src)]=sha(dest)
    cp(checkpoint,branch/PARENT)
    cp(checkpoint.with_name(checkpoint.stem+'_schema.json'),(branch/PARENT).with_name('output_000001_schema.json'))
    cp(parent/'config.json',branch/'config.json')
    for f in (parent/'results').iterdir():
        if f.is_file() and (f.name.startswith(('state_','seed_')) or f.name in ('history.csv','geology_metadata.json','coordinate_metadata.json')):
            cp(f,branch/'results'/f.name)
    with (branch/'results/history.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==checked['prefix_rows']+checked['new_steps']
    assert float(rows[-1]['time_s'])==last['time_s']
    journal=lines(parent/'results/accepted_output_journal.jsonl')
    assert journal[-1]['row']['time_s']==last['time_s']
    assert {k:str(v) for k,v in journal[-1]['row'].items()}==rows[-1]
    cfg=json.loads((branch/'config.json').read_text('utf8'))
    base=json.loads((source/'results/summary.json').read_text('utf8'))
    summary={k:base[k] for k in ('seed_time_s','seed_volume_m3','solver_commit','coordinates','seed_checks') if k in base}
    summary.update(config=cfg,final=journal[-1]['row'],reached_final_time=False,target_added_volume_m3=3.6,injection_schedule=cfg['injection_schedule'])
    dump(branch/'results'/'summary.json',summary)
    path='accepted_supply_guard/accepted_supply.jsonl'
    old=source/'patch_evidence'/path
    new=parent/'patch_evidence'/path
    if not new.exists():new=Path(json.loads((parent/'patch_evidence/ssd_spool.json').read_text('utf8'))['SSD_stage'])/path
    src_old=old.read_bytes();src_new=new.read_bytes()
    assert src_old.endswith(b'\n') and src_new.endswith(b'\n')
    dst=branch/'patch_evidence'/path
    dst.parent.mkdir(parents=True)
    dst.write_bytes(src_old+src_new)
    dump(branch/'lineage.json',dict(source_before_segment=str(source),source=str(parent),source_files_copied_byte_exact=files,
         supply_journals=[str(old),str(new)],supply_sha256=sha(dst),
         summary_origin='Exact seed metadata plus actual committed row from native accepted_output_journal.jsonl. Partial history only.',
         accepted_checks=checked))
    return branch
def start(source):
    script=D/'run2061.py'
    src=script.read_text('utf8')
    src=src.replace('        import modifications','        import bounded_controls as modifications')
    src=src.replace('    assert sha(asserts)==sha(S/PARENT)','    assert sha(asserts)==sha(ARCHIVED/PARENT)').replace('==sha((S/PARENT).with_name','==sha((ARCHIVED/PARENT).with_name')
    src=src.replace('    if args.mode!=',"""    ctl.update(continuation_source=str(S),current_checkpoint_sha256=sha(S/PARENT),resume_sha256=sha(RESUME))
    if args.mode!=""")
    ns={'__file__':str(script),'__name__':'continuation2061','RESUME':Path(__file__)}
    exec(compile(src,str(script),'exec'),ns)
    ns.update(ARCHIVED=S,S=source)
    return ns['driver']()
if __name__=='__main__':
    names=sys.argv.pop(1).split(',')
    raise SystemExit(start(snapshot(names)))

