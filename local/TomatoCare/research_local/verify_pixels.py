"""EXIF fixture and registry integrity checks. No photo files created."""
from .artifacts import read,REG,ROOT,metadata,backbone
from backend.m2 import decode_image,preprocess
from PIL import Image,ImageOps
import io,numpy as np
assert REG["models"]==read(ROOT/"TC_UI05/registry.json")["models"]
for model in REG["models"]:
    metadata(model)
    backbone(model)
im=Image.new("RGB",(57,91),"green")
im.paste((255,0,0),(0,0,21,18))
exif=im.getexif()
exif[274]=6
f=io.BytesIO()
im.save(f,format="JPEG",exif=exif)
raw=f.getvalue()
with Image.open(io.BytesIO(raw)) as src:
    expected=src.transpose(Image.Transpose.ROTATE_270).convert("RGB")
    expected=expected.resize((224,224),Image.Resampling.BILINEAR)
    arr=np.asarray(expected,dtype=np.float32)/255
    arr=(arr-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
with decode_image(raw) as decoded:
    assert decoded.size==(91,57)
    assert np.array_equal(preprocess(decoded),arr.transpose(2,0,1)[None])
print("PASS EXIF 6, exact RGB tensor, 10 metadata and head hashes, 10 full backbone hashes.")
