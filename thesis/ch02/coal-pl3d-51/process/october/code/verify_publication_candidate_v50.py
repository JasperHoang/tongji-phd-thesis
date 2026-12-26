"""Read-only release checks for the separate website candidate; no PDE/import run."""
from pathlib import Path
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import unquote
import hashlib
import json
import re
import argparse
import psutil
from PIL import Image
from volume_schedule import pumped
import current_publication_sources_v50 as sources

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / 'final_visuals_v49/site_candidate'
IS_ACTUAL = False


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cards = []; self.links = []; self.images = []
        self.article = None; self.card_tags = {}; self.card_images = {}

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if tag == 'article':
            self.article = d['id']; self.cards.append(self.article); self.card_tags[self.article] = []
        if self.article: self.card_tags[self.article].append(tag)
        if tag == 'a': self.links.append(d.get('href', ''))
        if tag == 'img':
            self.images.append(d['src'])
            if self.article: self.card_images[self.article] = d['src']

    def handle_endtag(self, tag):
        if tag == 'article': self.article = None


def main():
    record = read(CANDIDATE/'comparison.json'); ledger = read(CANDIDATE/'source_ledger_snapshot.json')
    rows = record['source_rows']; by = {r['case_id']: r for r in rows}; lb = {r['case_id']: r for r in ledger['rows']}
    assert len(rows) == len(by) == 51
    assert [r['depth_m'] for r in rows] == list(range(1950, 2101, 3))
    assert record['qualified_case_count'] == sum(r['qualified_volume'] for r in rows) == sum(r['status']=='已验收' for r in ledger['rows'])
    assert record['source_ledger_snapshot_sha256'] == sha(CANDIDATE/'source_ledger_snapshot.json')
    checks = []
    for r in rows:
        l = lb[r['case_id']]
        assert r['source_sha256'] == sha(Path(r['source'])) == l['source_sha256']
        assert r['qualified_volume'] == (l['status'] == '已验收')
        assert abs(r['elapsed_s']-l['accepted_elapsed_s']) < 1.e-7
        assert abs(r['added_volume_m3']-l['added_injection_m3']) < 1.e-7
        assert r['planned_schedule'] == l['planned_schedule']
        assert abs(pumped(r['config'], r['seed_time_s']+r['elapsed_s'], r['seed_time_s'])-r['added_volume_m3']) < 1.e-7
        assert abs(pumped(r['config'], r['seed_time_s']+r['planned_final_elapsed_s'], r['seed_time_s'])-3.6) < 1.e-7
        assert r['geometry_audit']['passed']
        checks.append(dict(case_id=r['case_id'], source_sha256=r['source_sha256'], qualified=r['qualified_volume']))
    launch = read(ROOT/'verification/publication_v50_launch.json') if IS_ACTUAL else None
    newtext = (ROOT/'index.html' if IS_ACTUAL else CANDIDATE/'preview.html').read_text(encoding='utf-8')
    baseline = Path(launch['backup_directory'])/'previous/index.html' if IS_ACTUAL else ROOT/'index.html'
    oldtext = baseline.read_text(encoding='utf-8')
    new = Page(); new.feed(newtext); old = Page(); old.feed(oldtext)
    expected = ['case-z'+str(z) for z in range(1950, 2101, 3)]
    assert new.cards == old.cards == expected
    assert [s for s in new.links if s.startswith('#case-z')] == ['#'+s for s in expected]
    assert new.card_tags == old.card_tags
    assert re.search(r'<style>(.*?)</style>', newtext, re.S).group(1) == re.search(r'<style>(.*?)</style>', oldtext, re.S).group(1)
    assert f'已验收 {record["qualified_case_count"]}/51' in newtext
    for href in new.links+new.images:
        if not href.startswith('#'): assert (ROOT/unquote(href.split('?')[0])).exists(), href
    for src in new.images:
        with Image.open(ROOT/unquote(src.split('?')[0])) as im: im.verify()
    image_hashes = {src.split('?')[0]:sha(ROOT/unquote(src.split('?')[0])) for src in new.images}
    final_manifest = read(ROOT/'final_visuals_v49/manifest.json')
    final_hashes = {Path(k).as_posix():v for k,v in final_manifest['figure_sha256'].items()}
    for name,digest in image_hashes.items():
        if name.startswith('final_visuals_v49/') and '/site_candidate/' not in name:
            assert final_hashes[name.removeprefix('final_visuals_v49/')] == digest
    for r in rows:
        if not r['qualified_volume']:
            image_path = ROOT/new.card_images['case-'+r['case_id']].split('?')[0]
            provenance = read(image_path.with_suffix('.json'))
            assert provenance['source_sha256'] == r['source_sha256']
            assert provenance['exact_front_clip'] and provenance['geometry_audit']['passed']
            assert abs(provenance['elapsed_s']-r['elapsed_s']) < 1.e-7
            assert abs(provenance['added_volume_m3']-r['added_volume_m3']) < 1.e-7
    for cid in ['z1968', 'z1992', 'z2007', 'z2028']:
        assert by[cid]['qualified_volume']
        assert 'final_visuals_v49/cases/'+cid+'.png' in new.card_images['case-'+cid]
    assert by['z2007']['rate_history_m3_min'] == '1.8 → 3.6 → 48'
    for r in rows:
        if not r['qualified_volume']:
            prefix = 'equal_volume_20261030' if IS_ACTUAL else 'site_candidate'
            assert prefix+'/figures/'+r['case_id']+'.png' in new.card_images['case-'+r['case_id']]
    # Plot regression: a real nonzero short edge survives, a true zero edge fails.
    np = sources.core.np; plt = sources.core.plt
    front = np.array([[0.,0.,1.e-12,0.],[1.e-12,0.,1.,0.],[1.,0.,1.,1.],[1.,1.,0.,1.],[0.,1.,0.,0.]])
    fig, ax = plt.subplots(); artist = ax.pcolormesh([0,1], [0,1], [[1.]])
    clip = sources.clip_saved_front_exact(artist, front, ax)
    assert len(clip.vertices) == 6 and any(np.array_equal(p,[1.e-12,0.]) for p in clip.vertices)
    bad = front.copy(); bad[0,2:] = bad[0,:2]
    try: sources.clip_saved_front_exact(artist, bad, ax)
    except AssertionError: pass
    else: raise AssertionError('A real zero edge was not rejected')
    plt.close(fig)
    actual = []
    for proc in psutil.process_iter(['pid','create_time','cmdline']):
        try:
            cmd = proc.info.get('cmdline') or []
            if any(str(ROOT/'code'/name) in cmd for name in ['publish_equal_volume.py','build_final_visuals_v49.py','watch_equal_volume_atlas.py']): actual.append(proc.info)
        except psutil.Error: pass
    report = dict(passed=True, checked_utc=datetime.now(timezone.utc).isoformat(),
        source_ledger_utc=ledger['captured_utc'], count=51, qualified=record['qualified_case_count'],
        added_recovery_cases=[{k:by[cid][k] for k in ['case_id','elapsed_s','added_volume_m3','rate_history_m3_min']}
                              for cid in ['z1968','z1992','z2007','z2028']],
        matching_original_css=True, matching_51_article_DOM_tags=True, matching_51_anchors=True,
        all_current_unfinished_maps_retained=True, all_geometry_checks_passed=True, all_rate_integrals_match=True,
        exact_short_edge_preserved=True, true_zero_edge_rejected=True,
        image_count=len(new.images), original_index_sha256=sha(ROOT/'index.html'),
        original_index_mtime_ns=(ROOT/'index.html').stat().st_mtime_ns,
        max_aperture_mm=max(r['max_aperture_mm'] for r in rows), publisher_identities=actual,
        image_sha256=image_hashes, all_qualified_image_hashes_match_final_manifest=True,
        all_unfinished_image_provenance_matches_current_source=True,
        source_checks=checks, candidate_html_sha256=sha(CANDIDATE/'preview.html'),
        candidate_comparison_sha256=sha(CANDIDATE/'comparison.json'),
        code_sha256={name:sha(ROOT/'code'/name) for name in ['publish_equal_volume.py','current_publication_sources_v50.py','equal_volume_plot_core.py']})
    if IS_ACTUAL:
        status = read(ROOT/'verification/equal_volume_updates_status.json')
        identity = launch['new_publisher']; process = psutil.Process(identity['pid'])
        assert abs(process.create_time()-identity['create_time']) < .001 and process.cmdline() == identity['cmdline']
        assert status['pid'] == identity['pid'] and status['status'] == 'running'
        assert status['qualified_case_count'] == record['qualified_case_count']
        revision = record['source_identity'][:20]
        assert 'const current='+json.dumps(revision) in newtext
        assert '"revision":"'+revision+'"' in (ROOT/'live_revision.js').read_text(encoding='utf-8')
        assert read(ROOT/'live_depth/manifest.json') == record
        for name,digest in record['figure_sha256'].items(): assert sha(ROOT/name) == digest
        live_before = read(Path(launch['backup_directory'])/'processes_before.json')
        preserve = []
        for old in live_before:
            if old['pid'] in (50804,55956) or any(x.endswith('continue_full_state.py') for x in old['cmdline']):
                q = psutil.Process(old['pid'])
                assert abs(q.create_time()-old['create_time']) < .001 and q.cmdline() == old['cmdline']
                preserve.append(dict(pid=q.pid, create_time=q.create_time(), cmdline=q.cmdline()))
        for r in rows:
            if r['qualified_volume'] and not r['original_completed']:
                assert sources.terminal(Path(r['source_run']))
        report.update(actual_published=True, revision=revision, publisher_identity=identity,
            preserved_formal_and_plot_watcher_identities=preserve,
            all_qualified_terminal_audits_current=True, live_manifest_equals_comparison=True,
            backup_index_sha256=sha(baseline))
    output = ROOT/'verification/publication_v50_live_verification.json' if IS_ACTUAL else CANDIDATE/'verification.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k != 'source_checks'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--actual',action='store_true'); args=parser.parse_args()
    if args.actual:
        IS_ACTUAL=True; CANDIDATE=ROOT/'equal_volume_20261030'
    main()
