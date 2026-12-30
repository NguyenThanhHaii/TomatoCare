"""Read a stored Validation view or run an explicitly supplied file on local Lab."""
from pathlib import Path
from urllib.request import urlopen, Request
import sys, json, uuid
base="http://127.0.0.1:8014"
if sys.argv[1] in ("models","training","dataset","comparison","errors","ablation"):
    request=Request(base+"/api/v1/experiments/"+sys.argv[1])
else:
    path=Path(sys.argv[1])
    assert path.suffix.lower() in (".jpg",".jpeg",".png") and 0<path.stat().st_size<=10*1024**2
    ext=path.suffix.lower()
    mime="image/png" if ext==".png" else "image/jpeg"
    b=uuid.uuid4().hex
    data=(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="leaf{ext}"\r\nContent-Type: {mime}\r\n\r\n'.encode()+path.read_bytes()+f'\r\n--{b}--\r\n'.encode())
    request=Request(base+"/compare",data=data,headers={"Content-Type":"multipart/form-data; boundary="+b})
with urlopen(request,timeout=45) as response:
    print(json.dumps(json.load(response)["data"],ensure_ascii=False))
