"""Pair saved mtp-v1 headline rows; never treat unmatched/partial work as speedup."""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from mtp_profile import FIXTURE, measured_cases


def distribution(values):
    if not values:
        return None
    v=sorted(values)
    return dict(n=len(v),p50=statistics.median(v),p95=v[math.ceil(.95*len(v))-1] if len(v)>=20 else None,max=v[-1])


def runtime_counters(requests):
    rr=[x for x in requests if x.get("verify")]
    if not rr:return None
    totals={k:sum(x[k] for x in rr) for k in ("verify","correct","proposed_runtime")}
    return dict(**totals,acceptance=totals["correct"]/totals["proposed_runtime"] if totals["proposed_runtime"] else None)


def device_modes(r):
    """Frames are result-owned GPU spans, not additive pieces of request wall time."""
    if not r.get("frames"):return None
    from mtp_profile import classify
    modes=defaultdict(lambda:dict(count=0,seconds=0,new_prefill_positions=0,decode_rows=0))
    for frame in r["frames"]:
        key=classify(frame)
        if key=="idle":continue
        m=modes[key];s=frame["scheduled_requests"]
        m["count"]+=1;m["seconds"]+=frame["wall_time"]
        m["new_prefill_positions"]+=s["sum_prefill_tokens"]
        m["decode_rows"]+=s["num_decode_requests"]
    if "prefill" in modes:
        p=modes["prefill"];p["new_positions_per_active_second"]=p["new_prefill_positions"]/p["seconds"]
    if "decode" in modes and "mixed" not in modes:
        # Each normal generation request's first token comes from its final
        # prefill. With no mixed forward all remaining committed tokens
        # must come from pure decode, including accepted speculative tokens.
        d=modes["decode"];d["committed_tokens"]=sum(x["completion"]-1 for x in r["requests"])
        d["committed_tokens_per_active_second"]=d["committed_tokens"]/d["seconds"]
    return dict(modes)


def report(rows):
    pairs=defaultdict(dict)
    for r in rows:
        if r["version"]!="mtp-v1" or r["phase"]!="headline":continue
        if r.get("error") or r.get("errors"):raise ValueError("incomplete measurement")
        if r.get("fixture")!=FIXTURE:raise ValueError("wrong fixture revision")
        if r["role"] in ("seed","control"):continue
        if r["role"]!="measure":raise ValueError("unknown case role")
        key=(r["scenario"],r["pass"])
        if r["arm"] in pairs[key]:raise ValueError("duplicate arm/pass")
        pairs[key][r["arm"]]=r
    out=defaultdict(list)
    for (name,n),arms in sorted(pairs.items()):
        if set(arms)!={"on","off"}:raise ValueError(f"unpaired {name} pass {n}")
        a,b=arms["on"],arms["off"]
        def work(r):return [(x["prompt_sha"],x["prompt"],x["completion"],x["cached"]) for x in r["requests"]]
        if work(a)!=work(b):raise ValueError(f"unequal work: {name}")
        def metrics(r):
            rr=r["requests"]
            gaps=sorted(y-x for q in rr for x,y in zip(q["deliveries"],q["deliveries"][1:]))
            tt=sorted(x["ttft"] for x in rr)
            return dict(wall=r["wall"],aggregate_tps=r["aggregate_tps"],ttft_median=statistics.median(tt),
                        ttft_max=max(tt),delivery_gap_s=distribution(gaps),requests=len(rr),
                        latency_s=distribution([x["wall"] for x in rr]),
                        stream_decode_tps=distribution([x["decode_tps"] for x in rr if x["decode_tps"] is not None]),
                        draft=runtime_counters(rr),
                        free_min_mib=r["memory"]["vram_free_min"])
        out[name].append(dict(pass_id=n,on=metrics(a),off=metrics(b),
                              gain_pct=100*(b["wall"]/a["wall"]-1),
                              time_saved_pct=100*(1-a["wall"]/b["wall"]),
                              output_differences=sum(x["output_sha"]!=y["output_sha"] for x,y in zip(a["requests"],b["requests"]))))
    if set(out)!=measured_cases():raise ValueError(f"incomplete scenario set: {sorted(set(out)^measured_cases())}")
    if any({x["pass_id"] for x in v}!={1,2,3} for v in out.values()):
        raise ValueError("need measured pairs for passes 1, 2 and 3 for each case")
    return {k:dict(median_gain_pct=statistics.median(x["gain_pct"] for x in v),pairs=v) for k,v in out.items()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("files",nargs="+",type=Path)
    args=p.parse_args()
    rows=[json.loads(l) for f in args.files for l in f.read_text().splitlines()]
    headline=report(rows)
    diagnostics={}
    for r in rows:
        if r["phase"]!="diagnostic":continue
        if r.get("error") or r.get("errors") or r.get("fixture")!=FIXTURE:raise ValueError("invalid diagnostic")
        if r["role"] in ("seed","control"):continue
        if not r.get("frames"):raise ValueError("missing diagnostic frames")
        name=r["scenario"];arm=r["arm"]
        headline_s=statistics.median(x[arm]["wall"] for x in headline[name]["pairs"])
        if arm in diagnostics.setdefault(name,{}):raise ValueError("duplicate diagnostic arm")
        diagnostics[name][arm]=dict(modes=device_modes(r),shapes=r["shapes"],
            instrumented_s=r["wall"],instrumented_vs_headline_pct=100*(r["wall"]/headline_s-1))
    if any(r["phase"]=="diagnostic" for r in rows) and (
            set(diagnostics)!=set(headline) or any(set(d)!={"on","off"} for d in diagnostics.values())):
        raise ValueError("incomplete diagnostic coverage")
    print(json.dumps(dict(headline=headline,diagnostics=diagnostics),indent=2))
