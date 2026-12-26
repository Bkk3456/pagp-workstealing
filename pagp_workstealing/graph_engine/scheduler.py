"""Work-stealing scheduler (real threads) for one bulk-synchronous superstep.

Work model
----------
Every superstep (one BFS level / one PageRank iteration) is a contiguous range of
"virtual edge indices" [0, total). A task is a half-open sub-range (lo, hi).
Cost of a task ~ hi - lo edges, so a hub vertex with 20 000 edges is 20 000 units
of work, not 1 - this is what makes hub splitting possible.

Initial mapping (identical for both modes, so the comparison is fair):
    the frontier is split into P equal *vertex-count* blocks (classic static
    block partitioning). With skewed degrees these blocks have very unequal
    edge counts -> load imbalance.

Static mode   : worker i processes only its own block (in `grain`-sized chunks).
Stealing mode : per-worker deque, Cilk-style:
    * owner pops from the BOTTOM (right end, LIFO, cache-warm, smallest pieces);
    * a popped task larger than `grain` is split in half; the right half is
      pushed back on the owner's bottom, where it becomes stealable;
    * an idle worker picks a victim and steals from the TOP (left end, FIFO),
      which holds the oldest/largest piece -> one steal moves a lot of work and
      owner and thief touch opposite ends (less contention).

Termination detection
---------------------
`outstanding` = tasks sitting in deques + tasks being executed. It is incremented
on every push (initial tasks and split halves) and decremented when a task
finishes. An idle worker that fails to steal keeps probing until outstanding == 0.
Only an owner pushes to its own deque, and an owner never exits while its deque is
non-empty, so no task can be lost.
"""
from __future__ import annotations

import random
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

Task = Tuple[int, int, bool]          # (lo, hi, stolen_origin)


@dataclass
class WorkerStats:
    tasks_executed: int = 0
    edges_processed: int = 0
    edges_stolen: int = 0              # edges processed that originally belonged to another worker
    steals_ok: int = 0
    steal_attempts: int = 0            # every probe of a victim, successful or not
    busy_time: float = 0.0
    timeline: List[Tuple[float, float, bool]] = field(default_factory=list)


@dataclass
class SuperstepStats:
    step: int
    mode: str
    wall_time: float
    total_edges: int
    workers: List[WorkerStats]

    @property
    def edges_per_worker(self) -> List[int]:
        return [w.edges_processed for w in self.workers]


class WorkStealingScheduler:
    def __init__(self, num_workers: int = 4, stealing: bool = True, grain: int = 512,
                 victim: str = "random", seed: int = 0, record_timeline: bool = True,
                 max_timeline_events: int = 20_000, switch_interval: float = 5e-5,
                 emulate_us_per_edge: float = 0.0):
        if victim not in ("random", "round_robin", "richest"):
            raise ValueError("victim must be random | round_robin | richest")
        self.P = num_workers
        self.stealing = stealing
        self.grain = max(1, int(grain))
        self.victim = victim
        self.seed = seed
        self.record_timeline = record_timeline
        self.max_events = max_timeline_events
        # CPython hands the GIL to another thread every 5 ms by default; a shorter
        # interval lets threads interleave at task granularity (None = leave default).
        self.switch_interval = switch_interval
        # Emulated heavy work: sleep k * emulate_us_per_edge microseconds per task.
        # time.sleep releases the GIL, so threads genuinely overlap - this models a
        # GIL-free kernel (C/Numba/GPU) and makes real wall-clock speedup observable.
        self.emulate = emulate_us_per_edge * 1e-6
        self._step = 0

    # ------------------------------------------------------------------ #
    def run_superstep(self, ranges: Sequence[Tuple[int, int]],
                      task_fn: Callable[[int, int, Any], None],
                      make_local: Callable[[int], Any] = lambda w: []):
        """Execute one superstep.

        ranges     : P initial (lo, hi) ranges, one per worker.
        task_fn    : task_fn(lo, hi, local) does the real work for edges [lo, hi).
        make_local : creates each worker's private accumulator (no sharing -> no races).
        Returns (list_of_locals, SuperstepStats).
        """
        P = self.P
        assert len(ranges) == P
        deques = [deque() for _ in range(P)]
        locks = [threading.Lock() for _ in range(P)]
        stats = [WorkerStats() for _ in range(P)]
        locals_ = [make_local(w) for w in range(P)]
        count_lock = threading.Lock()
        outstanding = [0]

        for w, (lo, hi) in enumerate(ranges):
            if hi > lo:
                deques[w].append((lo, hi, False))
                outstanding[0] += 1

        t_start = time.perf_counter()
        mode = "stealing" if self.stealing else "static"

        def pop_own(w: int) -> Optional[Task]:
            with locks[w]:
                return deques[w].pop() if deques[w] else None

        def push_own(w: int, t: Task) -> None:
            with count_lock:
                outstanding[0] += 1
            with locks[w]:
                deques[w].append(t)

        def victim_order(w: int, rng: random.Random) -> List[int]:
            others = [v for v in range(P) if v != w]
            if self.victim == "random":
                rng.shuffle(others)
            elif self.victim == "round_robin":
                others = [(w + k) % P for k in range(1, P)]
            else:  # richest: unlocked peek at remaining work, largest first
                others.sort(key=lambda v: -sum(t[1] - t[0] for t in list(deques[v])))
            return others

        def try_steal(w: int, rng: random.Random) -> Optional[Task]:
            st = stats[w]
            for v in victim_order(w, rng):
                st.steal_attempts += 1
                with locks[v]:
                    if deques[v]:
                        lo, hi, _ = deques[v].popleft()      # steal from the TOP
                        st.steals_ok += 1
                        return (lo, hi, True)
            return None

        def execute(w: int, lo: int, hi: int, stolen: bool) -> None:
            st = stats[w]
            t0 = time.perf_counter()
            task_fn(lo, hi, locals_[w])
            if self.emulate:
                time.sleep((hi - lo) * self.emulate)
            t1 = time.perf_counter()
            st.tasks_executed += 1
            st.edges_processed += hi - lo
            if stolen:
                st.edges_stolen += hi - lo
            st.busy_time += t1 - t0
            if self.record_timeline and len(st.timeline) < self.max_events:
                st.timeline.append((t0 - t_start, t1 - t_start, stolen))

        def worker(w: int) -> None:
            rng = random.Random(self.seed * 1_000_003 + self._step * 101 + w)
            backoff = 1e-6
            while True:
                task = pop_own(w)
                if task is None:
                    if not self.stealing:
                        return
                    task = try_steal(w, rng)
                    if task is None:
                        with count_lock:
                            done = outstanding[0] == 0
                        if done:
                            return
                        time.sleep(backoff)                 # yield the GIL, exponential back-off
                        backoff = min(backoff * 2, 1e-3)
                        continue
                    # a stolen task is now owned by w: it was already counted in outstanding
                backoff = 1e-6
                lo, hi, stolen = task
                if self.stealing:
                    # lazy binary splitting: keep left half, expose right half to thieves
                    while hi - lo > self.grain:
                        mid = (lo + hi) // 2
                        push_own(w, (mid, hi, stolen))
                        hi = mid
                    execute(w, lo, hi, stolen)
                else:
                    for a in range(lo, hi, self.grain):          # same chunking, no sharing
                        execute(w, a, min(a + self.grain, hi), stolen)
                with count_lock:
                    outstanding[0] -= 1

        old_si = sys.getswitchinterval()
        if self.switch_interval:
            sys.setswitchinterval(self.switch_interval)
        try:
            threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(P)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            sys.setswitchinterval(old_si)
        wall = time.perf_counter() - t_start

        total = sum(hi - lo for lo, hi in ranges)
        processed = sum(s.edges_processed for s in stats)
        assert processed == total, f"lost work: processed {processed} of {total}"
        result = SuperstepStats(step=self._step, mode=mode, wall_time=wall,
                                total_edges=total, workers=stats)
        self._step += 1
        return locals_, result


def block_ranges(cum, num_items: int, P: int) -> List[Tuple[int, int]]:
    """Static block partition by ITEM COUNT, expressed as virtual-edge ranges.

    cum[i] = first virtual edge index of item i (cum has num_items + 1 entries).
    """
    bounds = [(num_items * w) // P for w in range(P + 1)]
    return [(int(cum[bounds[w]]), int(cum[bounds[w + 1]])) for w in range(P)]
