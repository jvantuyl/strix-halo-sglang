"""Fixed-work, counterbalanced profile for bench_qwen38.py. Private server only."""
import concurrent.futures as cf
import hashlib
import itertools
import json
import math
import os
import random
import re
import statistics
import subprocess
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from bench_qwen38 import MemorySampler, SHORT_PROMPT, make_prompt


FIXTURE = "native-prefix-v2"
PREFILLS = (128,2047,2048,2049,8192,32000,96000)
CONTEXTS = (128,8192,32000)
WIDTHS = (1,4,8,12)


def measured_cases():
    return ({f"prefill-{n}{suffix}" for n in PREFILLS for suffix in ("","-hit")}
            | {f"generation-{n}x{w}" for n in CONTEXTS for w in WIDTHS}
            | {"forced-4-8193","forced-4-8193-hit","forced-12-8193","mixed-18+2x26000"}
            | {f"concurrent-{w}" for w in (4,8,12)}
            | {f"single-{n}" for n in (128,2048,8192,16384,32000)})


def seed_length(n):
    # On this target a prefill can donate state on the 64-token grid,
    # but the next request can only look up through its penultimate token.
    # End the seed just past an interior checkpoint; leave a real tail.
    depth = ((n-2)//64)*64
    if depth<64:
        raise ValueError("no interior checkpoint for this fixture")
    return depth+1


def check_cache(name, results, expected):
    actual=[r["cached"] for r in results]
    assert len(actual)==len(expected) and all(
        isinstance(a,int) and (a==e if e is not None else a>0)
        for a,e in zip(actual,expected)), (name,actual,expected)


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def exact(n, seed=1771):
    return random.Random(seed).choices(range(256, 12000), k=n)


def ids_body(ids, budget, salt):
    return {"input_ids":ids, "cache_salt":salt, "stream":True,
            "sampling_params":{"temperature":0, "sampling_seed":1234, "ignore_eos":True, "max_new_tokens":budget}}


def chat_body(text, budget, salt, model):
    return {"model":model, "messages":[{"role":"user","content":text}], "stream":True, "seed":1234,
            "temperature":0, "ignore_eos":True, "max_tokens":budget, "cache_salt":salt,
            "stream_options":{"include_usage":True}, "return_spec_tokens_details":True}


LEGACY_PREFILL = re.compile(rb": prefilling, (\d+) tokens remaining")


def heartbeat(line):
    """Parse one patch 65 SSE comment into ``(state, tokens_remaining)``.

    Current images send one compact JSON object after the colon. Still-live
    and rollback images send the original plain `stream open` / `prefilling`
    text. Unrelated, idle and malformed comments yield None.
    """
    if line.startswith(b": {"):
        try:
            event = json.loads(line[2:])
        except ValueError:
            return None
        if not isinstance(event, dict):
            return None
        state = event.get("state")
        if state == "open":
            return "open", None
        remaining = event.get("tokens_remaining")
        if state == "prefilling" and isinstance(remaining, int) and not isinstance(remaining, bool):
            return state, remaining
        return None
    if line == b": stream open":
        return "open", None
    match = LEGACY_PREFILL.fullmatch(line)
    if match:
        return "prefilling", int(match.group(1))
    return None


def measure(srv, body, epoch, first_event=None):
    native = "input_ids" in body
    budget = body["sampling_params"]["max_new_tokens"] if native else body["max_tokens"]
    payload = json.dumps(body).encode()
    req = urllib.request.Request(srv.base + ("/generate" if native else "/v1/chat/completions"),
                                 payload, {"Content-Type":"application/json"})
    start = time.monotonic()
    arrivals, comments, opened, usage, spec, output, done = [], [], None, {}, None, [], False
    decoded = hashlib.sha256()
    previous = 0
    with urllib.request.urlopen(req, timeout=900) as response:
        for raw in response:
            line = raw.strip()
            now = time.monotonic()
            event = heartbeat(line)
            if event is not None:
                state, remaining = event
                if state == "open":
                    opened = now-start
                else:
                    comments.append([now-start, remaining])
            elif line == b"data: [DONE]":
                done = True
            elif line.startswith(b"data: "):
                data = json.loads(line[6:])
                if "error" in data:
                    raise RuntimeError("generation returned an SSE error")
                if native:
                    usage = data["meta_info"]
                    count = usage["completion_tokens"]
                    if count > previous:
                        arrivals.append(now-start)
                        previous = count
                    # Supports cumulative or incremental streaming of ids.
                    ids = data.get("output_ids", [])
                    if len(ids) == count:
                        output = list(ids)
                    elif len(output) + len(ids) == count:
                        output.extend(ids)
                    spec = usage
                else:
                    usage = data.get("usage") or usage
                    spec = (data.get("sglext") or {}).get("spec_tokens_details") or spec
                    for c in data["choices"]:
                        delta = c["delta"]
                        content = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                        if content:
                            decoded.update(content.encode())
                            arrivals.append(now-start)
                if arrivals and first_event is not None:
                    first_event.set()
    end = time.monotonic()
    count, pt = usage["completion_tokens"], usage["prompt_tokens"]
    assert done and count == budget and arrivals, (done,count,budget,len(arrivals))
    if native:
        assert len(output) == count and pt == len(body["input_ids"]), (len(output),count,pt)
        assert usage["finish_reason"]["type"]=="length"
    cached = usage.get("cached_tokens") if native else (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    # With cache reporting on, OpenAI omits prompt_tokens_details on zero hits.
    if not native and cached is None:
        cached = 0
    verify = (spec or {}).get("spec_verify_ct")
    ttft, wall = arrivals[0], end-start
    return dict(prompt=pt, completion=count, cached=cached, ttft=ttft, prefill_tps=pt/ttft,
                decode_tps=(count-1)/(wall-ttft) if count>1 else None, wall=wall,
                t_start=start-epoch, t_end=end-epoch, deliveries=arrivals, open_s=opened, blocks=comments,
                prompt_sha=digest(body["input_ids"] if native else body["messages"]),
                output_sha=digest(output) if native else decoded.hexdigest(),
                verify=verify, correct=(spec or {}).get("spec_num_correct_drafts") if verify else None,
                proposed_runtime=(spec or {}).get("spec_num_proposed_drafts") if verify else None)


def classify(frame):
    stats = frame.get("scheduled_requests", {})
    pre, dec = stats.get("sum_prefill_tokens",0), stats.get("num_decode_requests",0)
    sec = frame["wall_time"]
    mode = "mixed" if pre and dec else "prefill" if pre else "decode" if dec else "idle"
    assert math.isfinite(sec) and (sec == 0 if mode == "idle" else sec > 0), frame
    return mode


class Frames:
    """Fence each drained private workload with idle frames on one ordered PUB stream."""
    def __init__(self, endpoint):
        import msgspec
        import zmq
        self.decode = msgspec.msgpack.decode
        self.socket = zmq.Context.instance().socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.socket.setsockopt(zmq.RCVHWM, 100000)
        self.socket.connect(endpoint)
        self.last = None
        self.fence(False)

    def recv(self):
        assert self.socket.poll(15000), "timed out waiting for result-owned FPM fence"
        _, seq, raw = self.socket.recv_multipart()
        f = self.decode(raw)
        assert f["version"] == 1 and f["counter_id"] == int.from_bytes(seq,"big")
        assert self.last is None or self.last + 1 == f["counter_id"], "dropped FPM frames"
        self.last = f["counter_id"]
        return f

    def fence(self, active):
        # Called after the client completed; queued idle heartbeats from before
        # dispatch must not hide later active frames in the same socket backlog.
        frames = []
        deadline = time.monotonic()+30
        while time.monotonic()<deadline:
            f = self.recv()
            if classify(f)!="idle":
                frames.append(f)
            elif not self.socket.poll(250) and (frames or not active):
                return frames
        raise RuntimeError("missing active FPM coverage" if active else "no idle fence")


def shapes(frames):
    out = {}
    for f in frames:
        mode = classify(f)
        if mode == "idle":
            continue
        s = f["scheduled_requests"]
        key = f'{mode}:{s["num_prefill_requests"]}:{s["sum_prefill_tokens"]}:{s["num_decode_requests"]}'
        d = out.setdefault(key,dict(forwards=0,gpu_s=0))
        d["forwards"] += 1
        d["gpu_s"] += f["wall_time"]
    return out


def ple(invocation,t0,t1):
    if not invocation:
        return None
    p = subprocess.run(["journalctl","--user","-a","--no-pager","-o","cat",
                           f"_SYSTEMD_INVOCATION_ID={invocation}","--since",f"@{t0:.6f}",
                           "--until",f"@{t1:.6f}","--grep","hotset: [0-9]+/"],
                          capture_output=True)
    if p.returncode not in (0,1):
        raise RuntimeError("could not read private hotset reports")
    logs=p.stdout.decode(errors="replace")
    matches = re.findall(r"hotset: (\d+)/(\d+) \((\d+) fills, (\d+) ev, sz (\d+), (\d+) err\)",logs)
    if not matches:
        return None
    h,n,f,e,size,err=zip(*(map(int,m) for m in matches))
    assert not max(err), "PLE hotset reported errors"
    return dict(reports=len(matches),hits=sum(h),lookups=sum(n),fills=sum(f),evictions=sum(e),last_rows=size[-1])


def run_profile(args,srv):
    u=urlsplit(srv.base)
    if u.hostname!="127.0.0.1" or u.port in (None,8000,8001,8002) or not args.out or not args.arm:
        raise ValueError("mtp-v1 requires an explicit private loopback port, --out and --arm")
    info=srv.info()
    assert info["max_running_requests"]==12 and (info["speculative_algorithm"]=="EAGLE")== (args.arm=="on"),info
    fp=Frames(args.fpm) if args.fpm else None
    assert bool(fp)==(args.phase!="headline")
    mem=MemorySampler(args.container,period=.1)
    epoch=time.monotonic()
    def write(row):
        with Path(args.out).open("a") as f:
            print(json.dumps(dict(version="mtp-v1",fixture=FIXTURE,arm=args.arm,phase=args.phase,**{"pass":args.pass_id},
                                  invocation=args.invocation,server=info,config_sha=digest(info),**row),
                             allow_nan=False),file=f,flush=True)
    mem.start()
    def check_mem(t0):
        m=mem.window(t0,time.time())
        if (m.get("vram_free_min") or 0)<2048 or mem.sample()["vram_free"]<2048:
            raise RuntimeError(f"2 GiB VRAM guard: {m}")
        return m
    def group(name, jobs, *, staged=0, cache="cold", expected=None, expected_mixed=False, compare=None, role="measure"):
        if fp: fp.fence(False)
        t0=time.time()
        m0=mem.sample()
        assert m0["vram_free"]>=2048
        signals=[threading.Event() for _ in range(staged)]
        tick=time.monotonic()
        with cf.ThreadPoolExecutor(len(jobs)) as ex:
            pending=[ex.submit(measure,srv,b,epoch,ev) for b,ev in zip(jobs[:staged],signals)]
            if staged:
                for ev in signals: assert ev.wait(180),"generators never started"
            pending.extend(ex.submit(measure,srv,b,epoch) for b in jobs[staged:])
            results=[f.result() for f in pending]
        wall=time.monotonic()-tick
        end=time.time()
        m=check_mem(t0)
        frames=fp.fence(True) if fp else []
        stats=shapes(frames)
        total=sum(r["completion"] for r in results)
        write(dict(scenario=name,role=role,cache=cache,wall=wall,memory=m,completion_total=total,
                   aggregate_tps=total/wall,requests=results,shapes=stats if fp else None,
                   frames=frames if fp else None,ple=ple(args.invocation,t0,end),errors=[]))
        print(name, f"{wall:.2f}s, {total} tokens, {m['vram_free_min']} MiB free",flush=True)
        if expected is None:
            assert cache in ("cold","warm")
            expected=[0 if cache=="cold" else None]*len(jobs)
        check_cache(name,results,expected)
        if expected_mixed and fp:
            assert any(k.startswith("mixed:") for k in stats),f"{name}: no actual mixed forwards"
        if staged==12 and fp:
            assert any(f["scheduled_requests"]["num_decode_requests"]==12 and
                       f["queued_requests"]["num_prefill_requests"]>0 for f in frames),f"{name}: no observed queue at cap"
        if staged:
            assert min(r["t_end"] for r in results[:staged])>results[staged]["t_start"],"no client overlap"
        if args.arm=="off":assert not any(r["verify"] for r in results)
        if compare is not None:
            assert results[0]["output_sha"]==compare,"cold/prefix-hit greedy outputs differ"
        return results
    def cold(name,n,k): return ids_body(exact(n),k,name)
    def legacy():
        for n in (128,2048,8192,16384,32000):
            group(f"single-{n}",[chat_body(make_prompt(n),128,f"s-{n}",srv.model)])
        for w in (4,8,12):
            group(f"concurrent-{w}",[chat_body(f"Request {i}: {SHORT_PROMPT}",200,f"c{w}-{i}",srv.model) for i in range(w)])
        jobs=[chat_body(f"Request {i}: {SHORT_PROMPT}",200,f"mix-s{i}",srv.model) for i in range(18)]
        jobs += [chat_body(make_prompt(26000,f"variant {i}"),64,f"mix-l{i}",srv.model) for i in range(2)]
        group("mixed-18+2x26000",jobs)
    def prefill(n):
        key=f"prefill-{n}"
        a=group(key,[cold(key,n,1)])[0]
        if n==128:
            group(key+"-aligned-repeat",[cold(key,n,1)],compare=a["output_sha"],role="control")
        salt=key+"-hit"
        size=seed_length(n)
        group(key+"-seed",[cold(salt,size,1)],role="seed")
        group(salt,[cold(salt,n,1)],cache="warm",expected=[size-1],compare=a["output_sha"])

    def generation(n,w):
        ids=exact(n); size=seed_length(n); name=f"generation-{n}x{w}"
        group(name+"-seed",[ids_body(ids[:size],1,name)],role="seed")
        jobs=[ids_body(ids[:size]+exact(n-size,430+i),128,name) for i in range(w)]
        group(name,jobs,cache="warm",expected=[size-1]*w)

    def force(w,n,hot=False):
        name=f"forced-{w}-{n}"+("-hit" if hot else "")
        salt=name+"-tail"
        if hot: group(name+"-seed",[cold(salt,n-4096,1)],role="seed")
        gens=[ids_body(exact(128,221+i),256,f"{name}-{i}") for i in range(w)]
        rows=group(name,gens+[cold(salt,n,8)],staged=w,expected_mixed=w<12,cache="partial" if hot else "cold",
                   expected=[0]*w+[n-4097 if hot else 0])
        # Prefix populated by a mixed forward must reproduce the cold result.
        if w<12:
            group(name+"-repeat",[cold(salt,n,8)],cache="warm",compare=rows[-1]["output_sha"],role="control")
    try:
        # Only private radix cache. No host page eviction or production flush.
        srv.flush()
        r=group("first-parity",[cold("parity-a",1985,24)],role="control")[0]
        group("cold-parity",[cold("parity-b",1985,24)],compare=r["output_sha"],role="control")
        group("hit-parity",[cold("parity-a",1985,24)],cache="warm",compare=r["output_sha"],role="control")
        if args.arm=="on":
            assert r["verify"] and r["correct"]>0
            # Seed 1771, stock native cold output from the patch 57/61 parity test.
            assert r["output_sha"]=="d278073d061aee2c8b340da75d11962b12f1894b436c04ee1bf6bd74aab0cdde",r["output_sha"]
        if args.phase=="qualify":
            force(2,4097)
            return
        if args.phase=="fixture":
            for n in (128,2047,2048,2049): prefill(n)
            generation(128,4)
            force(4,8193,True)
            group("single-128",[chat_body(make_prompt(128),128,"s-128",srv.model)])
            return
        for n in PREFILLS: prefill(n)
        for n in CONTEXTS:
            for w in WIDTHS: generation(n,w)
        force(4,8193)
        force(4,8193,True)
        force(12,8193)
        legacy()
    except Exception as exc:
        write(dict(scenario="gate-failed",error=f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        mem.stop()
        mem.join()
        if fp:fp.socket.close(0)
