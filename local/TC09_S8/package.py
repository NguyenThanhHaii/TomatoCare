"""Create a public-data-limited academic review bundle from verified S8 outputs."""
from lock import *
import zipfile,shutil,re
def main():
    guard()
    target=O/'evidence'
    target.mkdir(exist_ok=True)
    entries=[]
    def include(path):
        assert path.is_file() and path.resolve().is_relative_to(O)
        entries.append(path)
    def copy(p,name=None):
        dst=target/(name or p.name)
        shutil.copyfile(p,dst)
        assert sha(p)==sha(dst)
        include(dst)
    for p in [F,A,U,ev.work/'selection.json',ev.work/'policy.json',R/'TC_NEXT/model_contract.json',s/'registration_draft.json',s/'evaluate.py',s/'common.py',tc/'tools/freeze.py',tc/'tools/verify.py',tc/'tools/split.py',tc/'tools/policy.py',P/'scripts/exp08.py',P/'scripts/scan.py',R/'TC_NEXT06/precheck.py',R/'TomatoCare/research_local/engine.py',R/'TomatoCare/research_local/artifacts.py',R/'TomatoCare/research_local/models.json',R/'TomatoCare/backend/m2.py']:
        copy(p)
    for d in D:copy(s/('results_'+d)/'complete.json',d+'_complete.json')
    copy(P/'reports/EXP08/summary.json','EXP08_summary.json')
    rr=[{k:r[k] for k in ['dataset','sample_id','group','y_true','source_label','source','source_type','decision','sha256']} for d in D for r in table(ext/d/'manifest.csv')]
    dump(target/'samples.csv',rr);include(target/'samples.csv')
    roi=[{k:r[k] for k in 'parent_id sample_id label_status roi_x roi_y roi_width roi_height copy_sha256 roi_sha256'.split()} for r in table(P/'manifests/ROI_manifest.csv')]
    dump(target/'roi.csv',roi);include(target/'roi.csv')
    hits=load(O/'validation.json')['checks']
    dump(target/'validation.csv',[dict(run_id=k,arch=q['arch'],n=q['n'],top1_matches=q['hits'],max_confidence_difference=q['max_conf_delta'],eligible=q['eligible']) for k,q in hits.items()])
    include(target/'validation.csv')
    for n in 'REPORT'.split():include(O/('S8_'+n+'.md'))
    for n in ('FINAL_METRICS.json MODEL_COMPARISON.csv D1_RESULTS.csv D2_RESULTS.csv D3_RESULTS.csv D4_ROI_RESULTS.csv LIMITATIONS.md REPRODUCE.md index.html ERRORS.csv complete.json D1_truth.csv D2_truth.csv D1_verify.json D2_verify.json protocol.json validation.json lab.py execute.py verify_only.py lock.py metrics.py plots.py report.py package.py check_results.py review_m2.py').split():include(O/n)
    for j in range(1,9):
        path,=O.glob(f'{j:02}_*.png')
        with Image.open(path) as im:
            assert im.width>=2000
            im.verify()
        include(path)
    loglines=[]
    for n in ['validation','freeze','D1','baselines','D2','D3','D4','metrics']:
        p=O/(n+'.log')
        if p.exists():
            loglines.append('['+n+']')
            loglines.extend(l for l in p.read_text(encoding='utf-8-sig',errors='replace').splitlines() if re.match('^(B[01][0-9] |S7 authorization|Checks passed|Registered before|M2 freeze|20[0-9]{2}-|VERIFIED)',l))
    (target/'run.log').write_text('\n'.join(loglines),encoding='utf8')
    include(target/'run.log')
    html=(O/'index.html').read_text(encoding='utf8')
    for path in re.findall('(?:src|href)="([^"]+)"',html):
        assert path.startswith('#') or (O/path) in entries,path
    assert len(set(entries))==len(entries)
    for p in entries:
        if p.suffix!='.png':
            text=p.read_text(encoding='utf-8-sig')
            assert not re.search(r'(?i)(?:[a-z]:[\\/]Users[\\/]|sb_secret_[0-9a-z_-]{12}|ghp_[a-z0-9]{12}|BEGIN[ ].*PRIVATE KEY)',text),p
            assert not any(r['original_filename'] in text for r in table(P/'inventory/personal_inventory.csv')),p
    sums=O/'SHA256SUMS.txt'
    sums.write_text(''.join(sha(p)+'  '+p.relative_to(O).as_posix()+'\n' for p in sorted(entries)),encoding='utf8')
    include(sums)
    subprocess.run([sys.executable,'-B',str(O/'check_results.py')],check=True)
    output=O/'S8_REVIEW.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for p in entries:z.write(p,p.relative_to(O).as_posix())
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None and len(z.namelist())==len(entries)
        for p in entries:assert z.read(p.relative_to(O).as_posix())==p.read_bytes()
    (O/'S8_REVIEW.sha256').write_text(sha(output)+'  S8_REVIEW.zip\n')
    print('PASS',len(entries),output.stat().st_size,sha(output))
if __name__=='__main__':main()
