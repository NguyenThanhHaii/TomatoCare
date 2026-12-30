"""Inspect loopback product routing, schema and deployed image. No private write."""
import sys,json,subprocess
from pathlib import Path
import httpx,openapi_spec_validator
root=Path(__file__).resolve().parents[2]
port=int(sys.argv[1])
assert port in (8012,8013)
client=httpx.Client(base_url="http://127.0.0.1:"+str(port),trust_env=False,timeout=20)
old=json.loads((root/"APP_EVIDENCE/openapi.json").read_text("utf-8-sig"))
new=client.get("/openapi.json").json()
openapi_spec_validator.validate(new)
for path,methods in old["paths"].items():
    if "/experiments/" in path:
        assert path not in new["paths"] and client.get(path).status_code==404
    else:
        assert new["paths"][path]==methods,path
assert sum(len(m) for m in new["paths"].values())==16
assert client.post("/compare").status_code in (404,405)
assert client.get("/compare").status_code==404
assert client.get("/lab").headers["location"]=="/"
assert client.get("/api/v1/model/info").json()["data"]["model"]["version"]=="m2-a763909c359c"
assert client.get("/health").json()["status"]=="ready"
assert "validatorUrl" in client.get("/docs").text
name="ui05trial-app-1" if port==8013 else "tomatocare-m2-app-1"
script="""import importlib.util as util,pathlib
assert not util.find_spec('torch') and not util.find_spec('torchvision')
files=list(pathlib.Path('/app').rglob('*'))
assert all(f.suffix not in ('.onnx','.pth','.pt') and f.name not in ('lab.json','lab.py','research_local') for f in files)
for f in files:
 if f.is_file() and f.suffix in ['.js','.css','.html','.py'] and 'swagger' not in f.parts:
  s=f.read_text()
  assert not any(key in s for key in ('/experiments/','AI Lab','TomatoCare Lab','/compare/','B08','/api/v1/experiments','Macro-F1','localhost:8014','127.0.0.1:8014')),f.name
print('Image inspection OK')
"""
subprocess.run(["docker","exec",name,"python","-c",script],check=True)
print(port,"16 product operations unchanged; six 404; no comparison, snapshot, torchvision, torch, research assets; legacy health and redirect OK")
(root/"UI05_EVIDENCE/product-openapi.json").write_text(json.dumps(new,indent=2),encoding="utf8")
