"""Compare every pair with a nonempty common prefix in a fixed-capacity sweep."""
import hashlib
from itertools import combinations
import numpy as np
from contract import trajectory, write


class SharedPrefixes:
    def __init__(self,cases,boundaries):
        self.fields=list(boundaries)
        seq={k:trajectory(c) for k,c in cases.items()}
        self.lengths={k:set() for k in seq}
        self.pairs=[]
        self.digests={}
        for x,y in combinations(seq,2):
            end=min(len(seq[x]),len(seq[y]))
            d=np.flatnonzero(seq[x][:end]!=seq[y][:end])
            n=int(d[0]) if d.size else end
            if n:
                self.pairs.append((x,y,n))
                self.lengths[x].add(n)
                self.lengths[y].add(n)
        if not self.pairs:
            raise ValueError("no common prefixes to compare")

    def add(self,key,a,b):
        if key in self.digests:
            raise ValueError("duplicate case")
        sizes=sorted(self.lengths[key])
        self.digests[key]={}
        for side,src in (("ms",a),("sg",b)):
            by_size={n:{} for n in sizes}
            self.digests[key][side]=by_size
            for field in self.fields:
                arr=src[field]
                cursor=0
                h=hashlib.sha256()
                for n in sizes:
                    # At row n-1 the two next-token targets may differ.
                    # Compare all logits there, but allow only n-1 labels.
                    stop=n-int(field=="target_logprob")
                    if stop>len(arr):
                        raise ValueError(("short boundary",key,field))
                    h.update(np.ascontiguousarray(arr[cursor:stop]))
                    by_size[n][field]=h.hexdigest()
                    cursor=stop

    def save(self,out):
        if self.digests.keys()!=self.lengths.keys():
            raise ValueError("incomplete prefix set")
        rows=[]
        for i,j,n in self.pairs:
            changes={}
            for side in ("ms","sg"):
                x=self.digests[i][side][n]
                y=self.digests[j][side][n]
                changes[side]=[f for f in self.fields if x[f]!=y[f]]
            rows.append(dict(left=i,right=j,length=n,changed=changes,
                             passed=not any(changes.values())))
        result=dict(pairs=len(rows),boundaries=len(self.fields),sides=2,
                    aligned_prefix_rows=sum(n for _,_,n in self.pairs),
                    passed=all(row["passed"] for row in rows),
                    failures=sum(not row["passed"] for row in rows))
        write(out/"shared_digests.json", self.digests)
        write(out/"shared_prefixes.json", dict(**result,details=rows))
        return result
