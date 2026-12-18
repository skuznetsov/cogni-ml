#!/usr/bin/env python3
"""Run SAM 3 HTTP click cases in a fresh local Studio on macOS."""
import argparse
import ctypes as ct
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import threading
import time


class Memory:
    """Sample simultaneous macOS physical footprint and RSS of Studio + its helpers."""
    def __init__(self, pid):
        self.pid = pid
        self.lib = ct.CDLL('/usr/lib/libproc.dylib')
        self.stop = threading.Event()
        self.peak = self.rss = self.worker_peak = 0
        self.workers = set()
        self.thread = threading.Thread(target=self.monitor, daemon=True)

    def sample(self):
        pids = [self.pid]
        footprint = rss = 0
        for pid in pids:
            children = (ct.c_int * 64)()
            self.lib.proc_listchildpids(pid, children, ct.sizeof(children))
            pids.extend(p for p in children if p > 0 and p not in pids)
            # sys/resource.h, rusage_info_v4: 16-byte UUID then 35 uint64 fields.
            buf = (ct.c_uint64 * 37)()
            if self.lib.proc_pid_rusage(pid, 4, ct.byref(buf)) != 0:
                continue
            rss += buf[8]
            footprint += buf[9]
            if pid != self.pid:
                self.workers.add(pid)
                self.worker_peak = max(self.worker_peak, buf[30])
        self.peak = max(self.peak, footprint)
        self.rss = max(self.rss, rss)
        return footprint

    def monitor(self):
        while not self.stop.wait(0.005):
            self.sample()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('studio', type=Path)
    parser.add_argument('assets', type=Path)
    parser.add_argument('cases', type=Path, help='JSON array of [image stem, ["+x,y", "-x,y", ...]]')
    parser.add_argument('output', type=Path)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    if not cases:
        parser.error('Expected at least one click case')
    if args.reference:
        baseline = json.loads((args.reference / 'results.json').read_text())['rows']
        if cases != [[row['name'], row['points']] for row in baseline]:
            parser.error('The reference used different inputs or point order')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    cmd = [args.studio.resolve(), os.environ['QWEN_IMAGE21_MODEL_DIR'], os.environ['QWEN_IMAGE21_GGUF'],
           (out / 'library').resolve(), str(port)]
    with (out / 'studio.log').open('w') as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=log)
        try:
            for _ in range(200):
                if server.poll() is not None:
                    raise RuntimeError('Studio failed to start')
                try:
                    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=110)
                    conn.connect()
                    break
                except ConnectionRefusedError:
                    time.sleep(0.05)
            else:
                raise TimeoutError('Studio did not listen')

            def post(path, data, mime='application/json'):
                conn.request('POST', path, data, {'Content-Type': mime})
                resp = conn.getresponse()
                body = resp.read()
                if resp.status not in (200, 201):
                    raise RuntimeError(f'HTTP {resp.status} for {path}')
                return body

            docs = {}
            for name, _ in cases:
                if name not in docs:
                    docs[name] = json.loads(post('/api/documents', (args.assets / (name + '.png')).read_bytes(), 'image/png'))
            memory = Memory(server.pid)
            before = memory.sample()
            memory.thread.start()
            rows = []
            previous = None
            for i, (name, clicks) in enumerate(cases):
                doc = docs[name]
                pts = [dict(x=int(p[1:].split(',')[0]), y=int(p.split(',')[1]), label=int(p[0] == '+')) for p in clicks]
                payload = json.dumps(dict(base_revision_id=doc['revision'], points=pts))
                start = time.perf_counter_ns()
                mask = post(f"/api/documents/{doc['id']}/segment", payload)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                filename = f'{i:03d}.png'
                (out / filename).write_bytes(mask)
                if not mask.startswith(b'\x89PNG\r\n\x1a\n'):
                    raise ValueError('Invalid PNG')
                if args.reference and mask != (args.reference / filename).read_bytes():
                    raise ValueError(f'Mask mismatch at {i}')
                phase = 'first' if not i else 'repeat' if name == previous else 'switch'
                rows.append(dict(name=name, points=clicks, phase=phase, ms=elapsed,
                                 sha256=hashlib.sha256(mask).hexdigest()))
                print(i, name, phase, round(elapsed, 2), flush=True)
                previous = name
            time.sleep(0.2)
            memory.stop.set()
            memory.thread.join()
            after = memory.sample()
            if not memory.workers or not before or not after or not memory.worker_peak:
                raise RuntimeError('Missing macOS memory data')
            events = re.findall(r'sam3 worker hit=(true|false) load_us=(\d+) encode_us=(\d+) decode_us=(\d+)',
                                (out / 'studio.log').read_text())
            if events or os.environ.get('SAM3_RESIDENT') == '1':
                if len(events) != len(rows):
                    raise ValueError('Missing worker timing events')
                for row, (hit, load, encode, decode) in zip(rows, events):
                    expected_hit = row['phase'] == 'repeat'
                    if (hit == 'true') != expected_hit or (int(encode) == 0) != expected_hit:
                        raise ValueError('Unexpected embedding reuse')
                    if (int(load) > 0) != (row['phase'] == 'first'):
                        raise ValueError('Unexpected model reload')
                    row.update(hit=expected_hit, load_us=int(load), encode_us=int(encode), decode_us=int(decode))
            timings = {}
            for phase in ('first', 'repeat', 'switch'):
                values = [r['ms'] for r in rows if r['phase'] == phase]
                if values:
                    timings[phase] = dict(n=len(values), median=statistics.median(values), min=min(values), max=max(values))
            summary = dict(ms=timings, footprint_before=before, footprint_after=after, peak_footprint=memory.peak,
                           peak_rss=memory.rss, worker_lifetime_peak=memory.worker_peak, sampled_child_pids=len(memory.workers))
            print(json.dumps(summary))
            (out / 'results.json').write_text(json.dumps(dict(summary=summary, rows=rows), indent=2) + '\n')
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == '__main__':
    main()
