"""Step 0: prove Ray works on this machine.

What to look for in the output:
  * "Cluster resources" shows how many CPUs Ray will schedule on.
  * The 8 tasks report several different process IDs (PIDs) -> they ran in
    separate worker processes, i.e. in parallel, not one after another.
  * Total wall time is ~1s, not ~8s, even though each task sleeps 1s.
"""
import os
import time

import ray


@ray.remote
def slow_square(x: int) -> tuple[int, int]:
    time.sleep(1)                    # pretend this is real work
    return x * x, os.getpid()        # return the result + which process did it


def main() -> None:
    ctx = ray.init(include_dashboard=True)
    print(f"Dashboard URL      : http://{ctx.dashboard_url}")
    print(f"Cluster resources  : {ray.cluster_resources()}")

    t0 = time.perf_counter()
    refs = [slow_square.remote(i) for i in range(8)]   # schedule 8 tasks, returns instantly
    print(f"Submitted 8 tasks in {time.perf_counter() - t0:.3f}s (non-blocking)")
    results = ray.get(refs)                             # block until all done
    elapsed = time.perf_counter() - t0

    for i, (sq, pid) in enumerate(results):
        print(f"  task {i}: {i}^2 = {sq:<3} ran in PID {pid}")
    print(f"Distinct worker PIDs: {len({pid for _, pid in results})}")
    print(f"Wall time for 8 x 1s tasks: {elapsed:.2f}s  (serial would be ~8s)")

    ray.shutdown()


if __name__ == "__main__":
    main()
