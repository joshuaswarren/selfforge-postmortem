#!/usr/bin/env python3
"""Record demo.sh into an asciinema .cast file using a real pty (no deps).

Usage: python3 tools/make_cast.py
Writes demo/demo.cast (width 100, height 30).
"""
import json
import os
import pathlib
import pty
import select
import subprocess
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "demo" / "demo.cast"


def main():
    events = []
    t0 = [0.0]

    def stamp():
        return round(time.monotonic() - t0[0], 3)

    master, slave = pty.openpty()
    # fixed size for deterministic captures
    try:
        import fcntl
        import struct
        import termios
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    except (OSError, ImportError, AttributeError):
        pass  # non-tty host: default 80x24 applies
    env = dict(os.environ, TERM="xterm-256color", COLUMNS="100", LINES="30")
    p = subprocess.Popen(["bash", "demo/demo.sh"], cwd=ROOT, stdin=slave,
                         stdout=slave, stderr=subprocess.STDOUT, env=env,
                         close_fds=True)
    os.close(slave)
    t0[0] = time.monotonic()
    out_chunks = 0
    while True:
        r, _, _ = select.select([master], [], [], 0.2)
        if r:
            try:
                data = os.read(master, 65536)
            except OSError:
                break
            if not data:
                break
            events.append([stamp(), "o", data.decode("utf-8", "replace")])
            out_chunks += 1
        if p.poll() is not None and not r:
            try:
                data = os.read(master, 65536)
                if data:
                    events.append([stamp(), "o", data.decode("utf-8", "replace")])
                    continue
            except OSError:
                pass
            break
    os.close(master)
    header = {"version": 2, "width": 100, "height": 30,
              "command": "bash demo/demo.sh",
              "title": "selfforge-postmortem: 240-run long-context postmortem"}
    with open(OUT, "w") as f:
        f.writelines([json.dumps(header) + "\n"]
                     + [json.dumps(e) + "\n" for e in events])
    print(f"wrote {OUT}: {len(events)} events, {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
