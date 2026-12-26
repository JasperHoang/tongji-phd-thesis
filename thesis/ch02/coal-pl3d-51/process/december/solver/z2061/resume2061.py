"""Build accepted-only input from a verified partial continuation, then invoke the same solver."""
from run2061 import *
import shutil,csv
def branch(origin):
    from audit2061 import do_audit
    audit=do_audit(origin)
    if not audit['passed'] or audit['terminal']:raise ValueError(audit)
    new=D/('source_'+origin.name)
    current=json.loads((origin/'continuation_manifest.json').read_text('utf8'))
    prior=Path(current['source'])
    in_path=origin/'capture'/'last_accepted_full.npz'
    schema=in_path.with_name(in_path.stem+'_schema.json')
    if (new/'lineage.json').is_file():
        binding=json.loads((new/'lineage.json').read_text('utf8'))
        assert sha(in_path)==binding['raw_parent_sha256']==sha(new/PARENT)
        assert sha(schema)==sha((new/PARENT).with_name('output_000001_schema.json'))
        assert sha(new/'results/history.csv')==sha(origin/'results/history.csv')
        return new
    new.mkdir()
    files={}
    def verified_copy(src,dest):
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
        files[str(src)]=sha(src)
        assert sha(dest)==files[str(src)]
    verified_copy(in_path,new/PARENT)
    verified_copy(schema,(new/PARENT).with_name('output_000001_schema.json'))
    verified_copy(origin/'config.json',new/'config.json')
    for src in (origin/'results').iterdir():
        if src.is_file():verified_copy(src,new/'results'/src.name)
    journal='patch_evidence/accepted_supply_guard/accepted_supply.jsonl'
    (new/journal).parent.mkdir(parents=True)
    with (new/journal).open('wb') as dst:
        for run in (prior,origin):
            data=(run/journal).read_bytes()
            if not data.endswith(b'\n'):raise ValueError('Missing line terminator')
            dst.write(data)
    dump(new/'lineage.json',dict(parent=str(origin),source_run=str(prior),raw_parent_sha256=sha(in_path),
         unmodified_inputs=files,supply_sources=[str(prior/journal),str(origin/journal)],supply_sha256=sha(new/journal),
         note='The accepted journal concatenates prior and parent certificates without editing any row. Repeated native entries are checked for identity.'))
    return new
def main():
    setup()
    parent=(D/sys.argv.pop(1)).resolve()
    assert parent.parent==D
    source=branch(parent)
    script=Path(__file__).with_name('run2061.py')
    src=script.read_text('utf8')
    old='    assert sha(asserts)==sha(S/PARENT)'
    new='    assert sha(asserts)==sha(ARCHIVED/PARENT)'
    assert src.count(old)==1
    src=src.replace(old,new).replace('==sha((S/PARENT).with_name','==sha((ARCHIVED/PARENT).with_name')
    src=src.replace('    if args.mode!=',"""    ctl.update(continuation_source=str(S),current_checkpoint_sha256=sha(S/PARENT),resume_sha256=sha(RESUME))
    if args.mode!=""")
    ns={'__file__':str(script),'__name__':'continuation2061','RESUME':Path(__file__)}
    exec(compile(src,str(script),'exec'),ns)
    ns.update(ARCHIVED=S,S=source)
    return ns['driver']()
if __name__=='__main__':raise SystemExit(main())

