"""Create the row-level provenance and recount the original Table I/II scan batches."""
import csv
import json
import math
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def table_i():
    folder=ROOT/"table_I"/"results"
    raw=next(folder.glob("*grid21*.json"))
    data=json.loads(raw.read_text())
    counts=Counter((r["m"],round(r["result"]["lam_max"])) for r in data["records"])
    if len(data["records"])!=1002 or [sum(counts[m,j] for m in (6,7,8)) for j in (1,2,3)]!=[138,755,109]:
        raise ValueError("The archive disagrees with the reported endpoint counts")
    write_csv(folder/"sample_counts.csv",[{"m":m,**{f"near_s_{j}":counts[m,j] for j in (1,2,3)}} for m in (6,7,8)])
    rows=[]
    for i,r in enumerate(json.loads((folder/"representatives.json").read_text())["records"],1):
        v=r["result"]
        if len(v["scans"])!=21 or not all(p["ok"] and p["kl"]<1e-7 for p in v["scans"]):
            raise ValueError("A Table I target failed")
        if max(v["bestmin_kl"],v["bestmax_kl"])>1e-7 or abs(v["lam_max"]-i)>.003 or v["lam_min"]>.003:
            raise ValueError("Unexpected Table I endpoints")
        rows.append(dict(row=i,paulis=" ".join(r["labels"]),seed=r["seed"],targets=21,
                         accepted=21,s_min=v["lam_min"],s_max=v["lam_max"]))
    write_csv(folder/"representatives.csv",rows)

def table_ii():
    folder=ROOT/"table_II"/"results"
    desired=[
        ("XXX IZX IXI YYI YIZ","empty"),("XXI YXZ ZZZ YIX IZI IYZ","empty"),
        ("XIY ZXY YYZ XXY ZXI","{0}"),("IIX YIX IYX YYZ XIX XXY","{0}"),
        ("IZX XIY XIZ IXZ IYI","[0,sqrt(0.75)]"),("XYI XZY YIZ IZZ XIX IXX","[0,sqrt(2)]"),
        ("YXX XXI YXZ YIX IZI","{0,1}"),("YXX YYI ZII IIZ IZY YIX","{0,1}")]
    index={}
    batches=[]
    for p in sorted(folder.glob("*.json")):
        d=json.loads(p.read_text())
        cnt=Counter()
        for pos,r in enumerate(d["records"]):
            v=r["result"]
            if not v["feasible"]:
                status="no feasible frame found"
            elif max(v["bestmin_kl"],v["bestmax_kl"])>d["metadata"]["tol_kl"]:
                status="endpoint failed"
            elif v["lam_max"]-v["lam_min"]<=1e-3:
                status="narrow"
            elif v["all_ok"]:
                status="wide, all targets passed"
            else:
                status="wide, some targets missed"
            cnt[status]+=1
            index.setdefault(tuple(r["labels"]),[]).append((p.name,pos,d,v,status))
        if len(d["records"])==1000:
            m=d["metadata"]["sizes"][0]
            row={"m":m,**{k:cnt[k] for k in ("no feasible frame found","narrow","wide, all targets passed","wide, some targets missed","endpoint failed")}}
            expected={5:(253,458,108,72,109),6:(372,448,59,58,63)}
            if tuple(list(row.values())[1:])!=expected[m]:
                raise ValueError("Endpoint-qualified count mismatch")
            batches.append(row)
    rows=[]
    for i,(words,printed) in enumerate(desired,1):
        [(file,pos,d,v,status)]=index[tuple(words.split())]
        rows.append(dict(row=i,paulis=words,printed_lambda=printed,source=file,record_index_zero_based=pos,
                         seed=d["metadata"]["seed"],scan_outcome=status,s_min=v.get("lam_min"),s_max=v.get("lam_max"),
                         endpoint_min_kl=v.get("bestmin_kl"),endpoint_max_kl=v.get("bestmax_kl"),
                         targets=len(v.get("scans",[])),accepted=sum(p["ok"] for p in v.get("scans",[]))))
    write_csv(folder/"representatives.csv",rows)
    write_csv(folder/"sample_counts.csv",batches)

if __name__=="__main__":
    table_i()
    table_ii()
