"""Temporary PostgreSQL integration with no published ports, using Docker Desktop."""
import secrets
import subprocess
import time
from pathlib import Path
from uuid import uuid4
root=Path(__file__).resolve().parents[2]
name="tcpg-"+uuid4().hex[:10]
key=secrets.token_hex(24)
def run(*args):
    result=subprocess.run(["docker",*args],capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stderr[-500:].replace(key,"***"))
    return result.stdout.strip()
run("network","create","--internal",name)
try:
    run("run","--network",name,"-d","--name",name,"-e","POSTGRES_PASSWORD="+key,"--tmpfs","/var/lib/postgresql/data","postgres:16-alpine")
    try:
        for _ in range(60):
            try:
                run("exec",name,"pg_isready","-h","127.0.0.1","-U","postgres")
                break
            except RuntimeError:time.sleep(1)
        mounts=[]
        for src,dest in [(root/"TC09_U/M2/candidate.onnx","/models/candidate.onnx"),(root/"TC09/work/policy.json","/models/policy.json"),(root/"TomatoCare/frontend/tests/fixtures/design-leaf.png","/leaf.png"),(Path(__file__).with_name("docker_check.py").resolve(),"/check.py")]:
            mounts+=["--mount",f"type=bind,source={src},target={dest},readonly"]
        app=name+"-app"
        run("run","-d","--name",app,"--network",name,*mounts,"-e",f"DATABASE_URL=postgresql://postgres:{key}@{name}:5432/postgres","tomatocare-m2:ui05")
        try:
            run("exec",app,"python","/check.py","inside")
            count=run("exec",name,"psql","-U","postgres","-Atc","select count(*) from pg_tables where schemaname='public'")
            assert count=="7"
            print("PASS PostgreSQL 16 local, 7 tables, prediction, review, storage on local filesystem, history and deletion")
        finally:run("rm","-f",app)
    finally:run("rm","-f",name)
finally:run("network","rm",name)
