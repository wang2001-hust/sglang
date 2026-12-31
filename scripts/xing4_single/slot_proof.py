"""In-flight BF16 GMM row fingerprints, then independent token/slot reconstruction.

No cross-run data are read by a worker. The checker reconstructs stable
within-expert order and the physical all-to-all transpose from captured IDs.
Per-slot input and pre-combine output digests are compared only after mapping
back to real (absolute_token, topk_slot, expert) coordinates. Safety rows and
SP padding have their own checks and never count as real traffic.
"""
from pathlib import Path
import argparse
import hashlib
import numpy as np
from contract import E,H,K,EP,TP,WORLD,LAYERS,read,write,array_hash,load_cases,trajectory
from analyze import require, same


def row_hashes(value):
    if (value.ndim!=2 or value.shape[1]!=H or value.dtype!=np.float32 or
            not np.isfinite(value).all() or np.any(value.view(np.uint32)&65535)):
        raise ValueError("finite BF16 rows required")
    words=(value.view(np.uint32)>>16).astype("<u2")
    return np.frombuffer(b"".join(hashlib.sha256(row).digest() for row in words),
                         np.uint8).reshape(len(words),32).copy()


_ZERO_SHA = np.frombuffer(hashlib.sha256(bytes(2*H)).digest(), dtype=np.uint8)


def raw_hashes(words):
    """Hash each observed BF16 row exactly. Reuse the digest only for all-zero bytes."""
    if words.dtype!=np.dtype("<u2") or words.ndim!=2 or words.shape[1]!=H:
        raise ValueError("expected [rows, hidden] little-endian BF16 words")
    words=np.ascontiguousarray(words)
    # Signed zero has a nonzero sign bit and must NOT hit the all-zero case.
    active=np.bitwise_or.reduce(words,axis=1)!=0
    selected=words[active] if not active.all() else words
    if np.any((selected & np.uint16(0x7f80))==0x7f80):
        raise ValueError("nonfinite raw BF16")
    rows=np.empty((len(words),32),np.uint8)
    rows[~active]=_ZERO_SHA
    proof=b"".join(hashlib.sha256(row).digest() for row in selected)
    rows[active]=np.frombuffer(proof,np.uint8).reshape(-1,32)
    return rows,int(len(words)-len(selected))


def torch_hashes(value):
    """Preserve BF16 over D2H. Only the CPU tensor is viewed as raw words."""
    import torch
    if value.dtype!=torch.bfloat16 or value.ndim!=2 or value.shape[1]!=H:
        raise ValueError("unexpected expert buffer")
    cpu=value.detach().cpu().contiguous()
    words=cpu.view(torch.int16).numpy().view(np.uint16).astype("<u2",copy=False)
    return raw_hashes(words)


def observe(record,i,inputs,outputs):
    from chain_common import payload
    for tag,value in (("in",inputs),("out",outputs)):
        if str(value.dtype).lower().split(".")[-1]!="bfloat16":
            raise ValueError("GMM boundary must use BF16")
        field=f"gmm_{tag}_{i}"
        if field in record.data:
            raise ValueError(("duplicate expert call",field))
        if hasattr(value,"asnumpy"):
            # Keep the training-side observer and host reconstruction independent.
            record.data[field]=row_hashes(payload(value))
        else:
            record.data[field],zero=torch_hashes(value)
            record.comm[i].setdefault("raw_bf16",{})[tag]=dict(
                rows=len(record.data[field]),zero_bytes_rows=zero,bytes_per_row=2*H)
        record.comm[i][field]=array_hash(record.data[field])


def source_order(ids):
    pos=np.arange(ids.size).reshape(ids.shape).T.reshape(-1)
    return pos[np.argsort(ids.reshape(-1)[pos],kind="stable")].astype(np.int32)


def reconstruct(group,records,i,n):
    origins,expert,inputs=[],[],[]
    s=group[0][f"ids_{i}"].shape[0]
    require(len(group)==len(records)==EP and 0<n<=s*TP,"source dimensions")
    for r,a in enumerate(group):
        ids=a[f"ids_{i}"]
        x=a[f"ffn_norm_{i}"]
        require(ids.shape==(s,K) and x.shape==(s,H) and ids.dtype==np.int32 and
                ids.min()>=0 and ids.max()<E,"source shape")
        origin=np.arange(r*s*K,(r+1)*s*K)
        if r==0:
            safe=np.arange(E*K,dtype=np.int32).reshape(E,K)%E
            ids=np.concatenate((safe,ids))
            x=np.concatenate((np.zeros((E,H),np.float32),x))
            origin=np.concatenate((np.arange(-E*K,0),origin))
        idx=a[f"order_{i}"]
        same(idx,source_order(ids),("K-major source sort",r,i))
        origins.append(origin[idx])
        expert.append(ids.ravel()[idx])
        inputs.append(row_hashes(x)[idx//K])
    expert=np.concatenate(expert)
    by_expert=np.argsort(expert,kind="stable")
    origins=np.concatenate(origins)[by_expert]
    expert=expert[by_expert]
    inputs=np.concatenate(inputs)[by_expert]
    counts=np.bincount(expert,minlength=E).reshape(EP,E//EP)
    cursor=0
    values=[]
    for r,(data,meta) in enumerate(zip(group,records)):
        q=meta[str(i)]
        stop=cursor+int(counts[r].sum())
        require(len(q["blocks"])==16 and q["ends"]==counts[r].cumsum().tolist()
                and q["ep_rank"]==r and q["combined"],"physical GMM split")
        hashes=[]
        for tag in ("in","out"):
            name=f"gmm_{tag}_{i}"
            v=data[name]
            require(v.shape==(stop-cursor,32) and v.dtype==np.uint8 and array_hash(v)==q[name],
                    ("damaged row fingerprints",r,name))
            hashes.append(v)
        same(hashes[0],inputs[cursor:stop],("wrong activation dispatched",i,r))
        values.append(np.stack(hashes,axis=1))
        cursor=stop
    require(cursor==E*K+s*TP*K and np.array_equal(np.sort(origins),np.arange(-E*K,s*TP*K)),
            "slot conservation")
    restore=np.argsort(origins)
    # Exclude safety and SP-only rows by origin, never by value or expert ID.
    live=restore[E*K:E*K+n*K]
    routed=expert[live].reshape(n,K)
    same(routed,np.concatenate([d[f"ids_{i}"] for d in group])[:n],"slot identity")
    return routed,np.concatenate(values)[live].reshape(n,K,2,32),s*TP*K-n*K


def collect(base,rank_meta,key,case,training):
    n=len(trajectory(case))
    raw=[key+".npz"] if training else sorted(
        f.name for f in (base/"rank0").glob(key+".*.npz"))
    values=[[] for _ in range(LAYERS)]
    cursor=tail=0
    for file in raw:
        if training:
            m=[row["cases"][key] for row in rank_meta]
            rows=n
        else:
            m=[read(base/f"rank{r}"/(file[:-4]+".json")) for r in range(WORLD)]
            end=m[0]["stop"]
            require(all(x["start"]==cursor and x["stop"]==end for x in m) and cursor<end<=n,
                    "schedule coverage")
            rows=end-cursor
        cursor+=rows
        # Load only the small evidence arrays. Full logits and activations are
        # independently checked by analyze.py and bound below by fingerprints.
        ranks=[]
        for r in range(WORLD):
            with np.load(base/f"rank{r}"/file,allow_pickle=False) as z:
                ranks.append({k:z[k] for k in z.files
                       if k.startswith(("ids_","order_","ffn_norm_","gmm_in_","gmm_out_"))})
        for i in range(LAYERS):
            part=slice(i//4*TP,(i//4+1)*TP)
            ids,v,t=reconstruct(ranks[part],[q["comm"] for q in m[part]],i,rows)
            values[i].append((ids,v))
            tail+=t
    require(cursor==n,"incomplete request")
    return [(np.concatenate(ids),np.concatenate(v)) for ids,v in map(lambda a:zip(*a),values)],dict(
           calls=len(raw)*LAYERS,safe=len(raw)*LAYERS*E*K,sp_tail=tail,real=n*K*LAYERS)


def check(ms,sg,comparison,out):
    summary=read(comparison/"summary.json")
    fp=read(comparison/"fingerprints.json")
    require(summary["passed"] and summary["ms"]==ms.name and summary["sg"]==sg.name
            and summary["tile_six"] and summary["envelope"]==192,"reference comparison")
    cases=load_cases(ms/"trajectory.json")
    conf=read(sg/"run.json")
    require(conf.get("k_major") and conf.get("slot_proof") and
            cases==load_cases(sg/"trajectory.json")==conf["cases"] and set(cases)==set(fp),
            "slot comparison config")
    for p in (ms,sg):
        require((p/"status.txt").read_text().strip()=="complete" and
                "--slot-proof" in (p/"flags.txt").read_text().split(),"durable captures required")
    ranks=[read(ms/f"rank{r}"/"topology.json") for r in range(WORLD)]
    result={}
    for key,c in cases.items():
        a,m=collect(ms,ranks,key,c,True)
        b,g=collect(sg,None,key,c,False)
        hashes=[]
        for i,((x,l),(y,r)) in enumerate(zip(a,b)):
            same(x,y,(key,i,"IDs"))
            require(array_hash(x)==fp[key]["ms"][f"ids_{i}"]==fp[key]["sg"][f"ids_{i}"],
                    "original IDs")
            same(l,r,(key,i,"expert input and output"))
            hashes.append(dict(layer=i,ids=array_hash(x),inputs=array_hash(l[:,:,0]),
                               outputs=array_hash(l[:,:,1]),rows=len(x)))
        require(len(hashes)==LAYERS and m["real"]==g["real"],"coverage")
        result[key]=dict(ms=m,sg=g,layers=hashes)
        print("EXPERT_ROWS",key,m["real"],flush=True)
    totals={side:{name:sum(row[side][name] for row in result.values())
                   for name in ("real","sp_tail","safe","calls")} for side in ("ms","sg")}
    write(out,dict(passed=True,ms=ms.name,sg=sg.name,comparison=comparison.name,
             physical_ep=EP,experts_per_tile=6,k_major=True,production_accepted=False,
             scope="Per-row SHA-256 on both BF16 expert boundaries, before inverse dispatch",
             totals=totals,cases=result))
    print("PASS",totals,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("ms","sg","comparison","out"):
        p.add_argument(name,type=Path)
    check(**vars(p.parse_args()))
