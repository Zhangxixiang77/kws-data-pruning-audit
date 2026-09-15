#!/usr/bin/env python3
"""Multi-connection HTTP(S) range downloader (aria2c substitute for sandboxes without root).

Usage: python3 parallel_download.py <url> <output_path> [num_connections]
Writes progress lines to stdout every 15 s so a log file can track it.
"""
import os
import sys
import threading
import time
import urllib.request

CHUNK = 4 * 1024 * 1024  # 4 MiB per range part


def head_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch_range(url, start, end, part_path, done_counter, lock, stop_flag):
    if os.path.exists(part_path) and os.path.getsize(part_path) == end - start + 1:
        with lock:
            done_counter[0] += end - start + 1
        return
    got = os.path.getsize(part_path) if os.path.exists(part_path) else 0
    while got < end - start + 1 and not stop_flag[0]:
        try:
            # FUSE-style mounts can drop un-synced files; re-create on demand
            if not os.path.exists(part_path):
                open(part_path, "wb").close()
                got = 0
            req = urllib.request.Request(url)
            req.add_header("Range", f"bytes={start + got}-{end}")
            with urllib.request.urlopen(req, timeout=120) as r, open(part_path, "ab") as f:
                while True:
                    buf = r.read(256 * 1024)
                    if not buf:
                        break
                    f.write(buf)
                    got += len(buf)
                    with lock:
                        done_counter[0] += len(buf)
        except Exception as e:
            print(f"[retry] part {part_path}: {e}", flush=True)
            time.sleep(5)


def download(url, out_path, nconn=16):
    total = head_size(url)
    print(f"[start] {url} -> {out_path} ({total/1e6:.1f} MB, {nconn} conns)", flush=True)
    tmpdir = f"{out_path}.parts{nconn}"  # parts layout depends on nconn; never mix
    os.makedirs(tmpdir, exist_ok=True)
    bounds = []
    step = (total + nconn - 1) // nconn
    for i in range(nconn):
        s = i * step
        e = min(total - 1, (i + 1) * step - 1)
        if s <= e:
            bounds.append((s, e, os.path.join(tmpdir, f"{i:04d}")))
    # pre-create part files: FUSE-style mounts can race on concurrent creates
    for _, _, p in bounds:
        if not os.path.exists(p):
            try:
                open(p, "ab").close()
            except OSError:
                pass
    done = [0]
    lock = threading.Lock()
    stop = [False]
    threads = [
        threading.Thread(target=fetch_range, args=(url, s, e, p, done, lock, stop), daemon=True)
        for s, e, p in bounds
    ]
    t0 = time.time()
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(15)
        el = time.time() - t0
        mb = done[0] / 1e6
        print(f"[prog] {mb:.0f}/{total/1e6:.0f} MB  {mb/max(el,1):.2f} MB/s  {el:.0f}s", flush=True)
    if stop[0]:
        raise RuntimeError("stopped")
    with open(out_path, "wb") as out:
        for _, _, p in bounds:
            with open(p, "rb") as f:
                while True:
                    b = f.read(CHUNK)
                    if not b:
                        break
                    out.write(b)
    for _, _, p in bounds:
        os.remove(p)
    os.rmdir(tmpdir)
    assert os.path.getsize(out_path) == total, "size mismatch"
    print(f"[done] {out_path} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    url, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    download(url, out, n)
