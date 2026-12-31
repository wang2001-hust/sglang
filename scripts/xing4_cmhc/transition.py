"""Compare already saved captures. No model inputs are supplied by another framework."""
import argparse
from pathlib import Path
import sys
import numpy as np
from check_vendor import require, save


def round_to_bf16(x):
    require(x.dtype == np.float32 and np.isfinite(x).all(), "finite FP32 only")
    u = np.ascontiguousarray(x).view(np.uint32)
    return ((u + np.uint32(0x7fff) + ((u >> 16) & 1)) & np.uint32(0xffff0000)).view("f4")


def one(original, current, v36, dest):
    sys.path.insert(0, str(v36.resolve()))
    import analyze as z
    from contract import read, load_cases, array_hash
    fields=list(z.order())
    require(len(fields)==99, "use the v36 analyzer")
    capture = []
    for m,g in [(original/"ms20",original/"sg30"),(current/"ms",current/"sg")]:
        mr=z.topology(m, True)
        gr=z.topology(g, False)
        a=load_cases(m/"trajectory.json")["A"]
        require(a == load_cases(g/"trajectory.json")["A"], "case")
        x,_=z.get_ms(m,a,"A",mr)
        y,_,steps=z.get_sg(g,a,"A")
        require(z.pair(x,y)["passed"], "within-path difference")
        resp=read(g/"A.response.json")
        greedy=z.compare_greedy(resp,a,x,y)
        require(greedy["passed"], "greedy")
        capture.append(dict(ms=x,sg=y,tokens=a,steps=steps,selected=greedy["tokens"]))
    first, second = capture
    require(first["tokens"]==second["tokens"] and first["steps"]==second["steps"], "input or schedule")
    result=dict(trace="A",within_path_both_passed=True,
                earlier_greedy=first["selected"], later_greedy=second["selected"],
                cross_run_equal=None,compared_boundaries=len(fields),production_accepted=False)
    for name in ("ms","sg"):
        left,right=first[name],second[name]
        report=z.pair(left,right)
        f="post_attn_0"
        r=round_to_bf16(left[f])
        require((right[f].view("u4") & 65535 == 0).all(), "non-BF16 updated state")
        result[name]=dict(first=report["first"],boundaries=report["boundaries"],
                          previous_rounded_vs_current=z.diff(r,right[f]),
                          earlier_sha256=array_hash(left[f]),later_sha256=array_hash(right[f]),
                          rounded_sha256=array_hash(r),
                          score_mean_abs=float(np.abs(left["target_logprob"].astype("f8")-
                                                      right["target_logprob"].astype("f8")).mean()))
    require(result["ms"]==result["sg"], "sides disagree about path change")
    result["cross_run_equal"]=not result["ms"]["first"]
    save(dest,result)
    print("FIRST",result["ms"]["first"])
    print("ROUND",result["ms"]["previous_rounded_vs_current"])
    print("TARGET",result["ms"]["boundaries"]["target_logprob"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("original","current","v36","dest"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    one(a.original,a.current,a.v36,a.dest)
