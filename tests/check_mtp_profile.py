import io
import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from mtp_profile import FIXTURE, PREFILLS, check_cache, classify, exact, ids_body, measure, measured_cases, seed_length, shapes
from mtp_report import device_modes, report, runtime_counters


class Profile(unittest.TestCase):
    def test_result_owned_shapes(self):
        def frame(seq,p,d,t):
            return dict(counter_id=seq,wall_time=t,scheduled_requests=dict(
                num_prefill_requests=int(p>0),sum_prefill_tokens=p,num_decode_requests=d))
        frames=[frame(5,2048,0,.8),frame(6,512,2,.2),frame(7,0,2,.1),frame(8,0,0,0)]
        self.assertEqual(list(map(classify,frames)),["prefill","mixed","decode","idle"])
        self.assertEqual(shapes(frames)["mixed:1:512:2"],dict(forwards=1,gpu_s=.2))
        self.assertEqual(shapes([]),{})
        self.assertIsNone(device_modes({"frames":None}))
        self.assertIsNone(runtime_counters([{"verify":None}]))
        self.assertEqual(runtime_counters([dict(verify=1,correct=3,proposed_runtime=3),
                                           dict(verify=2,correct=0,proposed_runtime=6)])["acceptance"],1/3)
        r=dict(frames=frames,requests=[dict(completion=3)])
        self.assertNotIn("committed_tokens", device_modes(r)["decode"])
        self.assertEqual(device_modes(dict(r,frames=[frames[0],frames[2]]))["decode"]["committed_tokens"],2)
        with self.assertRaises(AssertionError): classify(frame(9,0,2,0))

    def stream_fixture(self, comments):
        ids=exact(2049)
        data=comments
        for i in (1,2):
            d=dict(output_ids=[9]*i,meta_info=dict(completion_tokens=i,prompt_tokens=len(ids),
                    cached_tokens=1984,finish_reason=dict(type="length")))
            data+=b"data: "+json.dumps(d).encode()+b"\n\n"
        def run(payload):
            with patch("urllib.request.urlopen",return_value=io.BytesIO(payload)):
                return measure(NS(base="http://127.0.0.1:1234"),ids_body(ids,2,"hit"),time.monotonic())
        return run, data+b"data: [DONE]\n\n", data

    def test_native_counts_and_off_arm(self):
        run, complete, data=self.stream_fixture(
            b': {"type":"heartbeat","state":"open"}\n\n'
            b': {"type":"heartbeat","state":"prefilling","tokens_remaining":1}\n\n'
            b': {"type":"heartbeat","state":"prefilling","tokens_remaining":0}\n\n')
        row=run(complete)
        self.assertEqual([x[1] for x in row["blocks"]],[1,0])
        self.assertEqual((row["completion"],row["cached"],row["verify"]),(2,1984,None))
        self.assertEqual(len(row["deliveries"]),2)
        with self.assertRaises(AssertionError):run(data)

    def test_legacy_heartbeat_comments(self):
        # Still-live and rollback images emit patch 65's original plain text.
        run, complete, _=self.stream_fixture(
            b": stream open\n\n"
            b": prefilling, 1 tokens remaining\n\n"
            b": prefilling, 0 tokens remaining\n\n")
        row=run(complete)
        self.assertEqual([x[1] for x in row["blocks"]],[1,0])
        self.assertIsNotNone(row["open_s"])
        self.assertEqual((row["completion"],row["cached"]),(2,1984))

    def test_heartbeat_comments_ignore_unrelated_and_malformed(self):
        # Idle, unrelated, malformed and unknown JSON comments add no blocks,
        # while both known formats on the same stream stay in order.
        run, complete, _=self.stream_fixture(
            b": keep-alive\n\n"
            b": stream open\n\n"
            b': {"type":"heartbeat","state":"waiting"}\n\n'
            b': {"type":"heartbeat","state":"queued","earlier_queue_entries":3}\n\n'
            b": prefilling, nope tokens remaining\n\n"
            b": {not json}\n\n"
            b': {"type":"heartbeat","state":"prefilling","tokens_remaining":1}\n\n'
            b": prefilling, 0 tokens remaining\n\n")
        row=run(complete)
        self.assertEqual([x[1] for x in row["blocks"]],[1,0])
        self.assertIsNotNone(row["open_s"])

    def test_matched_three_passes(self):
        q=dict(prompt_sha="fixture",prompt=7,cached=0,output_sha="fixed",completion=4,
               deliveries=[.1,.2],ttft=.1,wall=.3,decode_tps=15.)
        rows=[dict(version="mtp-v1",fixture=FIXTURE,role="measure",phase="headline",scenario=name,arm=a,wall=w,aggregate_tps=4/w,
                   requests=[dict(q)],memory=dict(vram_free_min=3000),**{"pass":n})
              for name in measured_cases() for n in (1,2,3) for a,w in (("on",.3),("off",.6))]
        controls=[dict(rows[0],scenario="fixture-seed",role="seed")]
        self.assertEqual(report(rows+controls)["prefill-128-hit"]["median_gain_pct"],100.)
        with self.assertRaises(ValueError):report(rows[:-1])
        with self.assertRaises(ValueError):report(rows[6:])
        with self.assertRaises(ValueError):report([dict(rows[0],fixture="old"),*rows[1:]])
        with self.assertRaises(ValueError):report(rows+[dict(controls[0],error="failed")])
        rows[0]["requests"][0]["cached"]=1
        with self.assertRaises(ValueError):report(rows)

    def test_prefill_seed_geometry(self):
        # Exact observed GPU controls: 128 -> 128 misses, 65 -> 128 hits
        # 64, and 1985 -> 2048 hits 1984. Every seed ends inside its target.
        self.assertEqual(seed_length(128),65)
        self.assertEqual(seed_length(2048),1985)
        for n in PREFILLS:
            s=seed_length(n)
            self.assertLess(s,n)
            self.assertEqual(exact(s),exact(n)[:s])
            self.assertEqual((s-1)%64,0)
            self.assertGreater(s-1,0)

    def test_cache_gate_never_promotes_zero_or_missing_hit(self):
        check_cache("measured",[{"cached":0},{"cached":64}],[0,64])
        for bad in (0,None,128):
            with self.assertRaises(AssertionError):check_cache("warm",[{"cached":bad}],[64])
        with self.assertRaises(AssertionError):check_cache("cold",[{"cached":None}],[0])


if __name__=="__main__":unittest.main()
