"""Live GPU monitor — paralel çalıştırılır, GPU idle alarmı verir.

Kullanım:
    python -m src.scripts.gpu_monitor &
    MONITOR_PID=$!
    python -m src.scripts.gen_bc_dataset_jax ...
    kill $MONITOR_PID

Eğer GPU `idle_max_seconds` boyunca `util_threshold` altında kalırsa
FATAL exit. Ana iş scripti'nde CPU sızıntısı kalmış demek.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time


def monitor(interval: int = 10, util_threshold: int = 20, idle_max_seconds: int = 60):
    idle_seconds = 0
    last_print = time.time()
    while True:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
            ).decode().strip()
            util_str, mem_str = out.split(",")
            util = int(util_str.strip())
            mem = int(mem_str.strip())
        except Exception as e:
            sys.stderr.write(f"[gpu_monitor] nvidia-smi failed: {e}\n")
            sys.exit(2)

        now = time.time()
        if now - last_print > 30 or util < util_threshold:
            print(f"[gpu_monitor] util={util}%, mem={mem}MiB, idle={idle_seconds}s", flush=True)
            last_print = now

        if util < util_threshold:
            idle_seconds += interval
            if idle_seconds >= idle_max_seconds:
                sys.stderr.write(
                    f"FATAL: GPU idle for {idle_seconds}s "
                    f"(util<{util_threshold}%). CPU work alarm.\n"
                )
                sys.exit(1)
        else:
            idle_seconds = 0

        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--util-threshold", type=int, default=20)
    parser.add_argument("--idle-max", type=int, default=60)
    args = parser.parse_args()
    monitor(args.interval, args.util_threshold, args.idle_max)
