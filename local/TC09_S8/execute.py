"""Run once only after explicit S8 approval and verified validation replay."""
from pathlib import Path
import sys,os,subprocess,datetime
from concurrent.futures import ThreadPoolExecutor
O=Path(__file__).resolve().parent
def run(name,*args):
    print(datetime.datetime.now(datetime.timezone.utc),name,'start',flush=True)
    with (O/(name+'.log')).open('x',encoding='utf8') as log:
        rc=subprocess.call([sys.executable,'-B','-u',str(O/args[0]),*args[1:]],stdout=log,stderr=subprocess.STDOUT)
    print(datetime.datetime.now(datetime.timezone.utc),name,rc,flush=True)
    return rc
if __name__=='__main__':
    if sys.argv[1:]!=['--approved-S8'] or not (O/'validation.json').exists():raise SystemExit('not ready')
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    if run('freeze','lock.py','freeze'):raise SystemExit('freeze failed')
    with ThreadPoolExecutor(3) as workers:
        b=workers.submit(run,'baselines','lab.py','test')
        internal=workers.submit(run,'D1','lock.py','D1')
        results=[run(d,'lock.py',d) for d in ['D3','D4','D2']]
    if any(results+[b.result(),internal.result()]):raise SystemExit('check failed task logs')
    sys.exit(run('metrics','metrics.py'))
