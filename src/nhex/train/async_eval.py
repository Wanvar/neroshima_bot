"""
nhex.train.async_eval: GIL-free, CPU-capped persistent background evaluator process
with a thread-safe bounded LIFO candidate queue (evicting the oldest bottom entry
on overflow so the newest checkpoint is always evaluated first).

Features
--------
* Runs in a dedicated child OS process with `NUMBA_NUM_THREADS` / `OMP_NUM_THREADS`
  capped (default 2) and Windows `BELOW_NORMAL_PRIORITY_CLASS` so the main self-play
  & training loop stays unblocked at full speed.
* Isolated CUDA context with 2-slot GPU reuse (`cand_model` + `opp_model`, swapping
  `best` / `anchor` weights in-place in ~2 ms when configs match; dedicated lightweight
  inference slot if `anchor` uses a different preset/arch_version). CUDA Graphs capped
  to batch buckets <= eval_games (max 64) -> ~1.0-1.3 GB total worker VRAM.
* Atomic `best.pt` and `best_vs_s3.pt` promotion (single writer -> zero races).
* Clean JSON-line IPC over stdin/stdout -> main process prints results into the shared
  console and `train.log` under a thread-safe lock.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

RESULT_PREFIX = "__ASYNC_EVAL_RESULT__:"
READY_LINE = "__ASYNC_EVAL_READY__"


@dataclass
class EvalJob:
    iteration: int
    cand_path: str
    is_baseline: bool = False
    delete_after: bool = True


class BoundedLIFOQueue:
    """
    Thread-safe bounded LIFO stack (`maxlen` typically 3..5).
    * `push(job)` appends to the top; when full, drops the OLDEST item at the bottom
      (and returns it so the caller can clean up any temporary snapshot file).
    * `pop_latest()` blocks until an item is available (or closed) and pops the
      NEWEST item from the top.
    """

    def __init__(self, maxlen: int = 4):
        if maxlen < 1:
            raise ValueError("maxlen must be >= 1")
        self.maxlen = int(maxlen)
        self._buf: collections.deque[EvalJob] = collections.deque()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._closed = False
        self._in_flight = False

    def push(self, job: EvalJob) -> EvalJob | None:
        evicted: EvalJob | None = None
        with self._cv:
            if self._closed:
                return job
            if len(self._buf) >= self.maxlen:
                evicted = self._buf.popleft()  # drop oldest bottom item
            self._buf.append(job)
            self._cv.notify_all()
        return evicted

    def pop_latest(self) -> EvalJob | None:
        with self._cv:
            while not self._buf and not self._closed:
                self._cv.wait()
            if not self._buf:
                return None
            job = self._buf.pop()  # LIFO: take newest candidate from top
            self._in_flight = True
            return job

    def mark_done(self) -> None:
        with self._cv:
            self._in_flight = False
            self._cv.notify_all()

    def wait_until_idle(self) -> None:
        with self._cv:
            while self._buf or self._in_flight:
                self._cv.wait()

    def drop_all_except_newest(self) -> list[EvalJob]:
        """Keep only the single newest queued job (top of LIFO) and return all older jobs."""
        dropped: list[EvalJob] = []
        with self._cv:
            while len(self._buf) > 1:
                dropped.append(self._buf.popleft())
            self._cv.notify_all()
        return dropped

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def qsize(self) -> int:
        with self._lock:
            return len(self._buf)


class AsyncEvaluatorClient:
    """
    Main-process handle managing the bounded LIFO queue, coordinator thread,
    and persistent child evaluator process.
    """

    def __init__(
        self,
        run_dir: Path,
        best_ckpt_path: Path,
        eval_games: int = 64,
        eval_sims: int = 24,
        max_considered: int = 12,
        promote_threshold: float = 0.54,
        anchor_checkpoint: str = "",
        eval_threads: int = 4,
        queue_size: int = 4,
        low_priority: bool = False,
        use_cuda_graphs: bool = True,
        initial_best_s3: float = 0.0,
        initial_best_overall: float = 0.0,
        log_fn: Callable[[str], None] | None = None,
    ):
        self.run_dir = Path(run_dir)
        self.best_ckpt_path = Path(best_ckpt_path)
        self.eval_csv_path = self.run_dir / "eval_metrics.csv"
        self.log_fn = log_fn or (lambda msg: print(msg, flush=True))
        self.queue = BoundedLIFOQueue(maxlen=queue_size)
        self._state_lock = threading.Lock()
        self.best_s3_score = float(initial_best_s3)
        self.best_overall_score = float(initial_best_overall)
        self.anchor_label = Path(anchor_checkpoint).parent.name if anchor_checkpoint else "S2"

        if not self.eval_csv_path.exists():
            with self.eval_csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    ["iter", "eval_games", "eval_sec", "vs_anchor_or_s2", "vs_search3", "overall", "vs_best", "promoted", "champion", "anchor_label"]
                )

        # Spawn persistent worker with capped Numba/OMP threads & BELOW_NORMAL priority
        env = os.environ.copy()
        n_thr = str(max(1, int(eval_threads)))
        env["NUMBA_NUM_THREADS"] = n_thr
        env["OMP_NUM_THREADS"] = n_thr
        env["MKL_NUM_THREADS"] = n_thr
        env["OPENBLAS_NUM_THREADS"] = n_thr
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            sys.executable,
            "-u",
            "-m",
            "src.nhex.train.async_eval",
            "--run-dir", str(self.run_dir),
            "--best-ckpt", str(self.best_ckpt_path),
            "--eval-games", str(eval_games),
            "--eval-sims", str(eval_sims),
            "--max-considered", str(max_considered),
            "--promote-threshold", str(promote_threshold),
            "--initial-best-s3", str(initial_best_s3),
            "--initial-best-overall", str(initial_best_overall),
        ]
        if anchor_checkpoint:
            cmd.extend(["--anchor-checkpoint", str(anchor_checkpoint)])
        if not use_cuda_graphs:
            cmd.append("--no-cuda-graphs")

        creationflags = 0
        if os.name == "nt" and low_priority:
            creationflags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
            creationflags=creationflags,
        )

        # Forward any unexpected worker stderr lines to shared log
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name="AsyncEvalStderr", daemon=True)
        self._stderr_thread.start()

        # Wait until worker reports READY (models loaded & CUDA Graphs captured)
        ready = False
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            s = line.strip()
            if s == READY_LINE:
                ready = True
                break
            if s:
                self.log_fn(f"  [AsyncEval] {s}")
        if not ready:
            rc = self._proc.wait(timeout=5)
            raise RuntimeError(f"Async evaluator worker failed during startup (exit code {rc})")

        self._coord_thread = threading.Thread(target=self._coordinator_loop, name="AsyncEvalCoord", daemon=True)
        self._coord_thread.start()

    def _drain_stderr(self) -> None:
        assert self._proc.stderr is not None
        for line in self._proc.stderr:
            s = line.rstrip()
            if s:
                self.log_fn(f"  [AsyncEval][stderr] {s}")

    @staticmethod
    def _safe_unlink(path_str: str) -> None:
        try:
            Path(path_str).unlink(missing_ok=True)
        except OSError:
            pass

    def submit(
        self,
        iteration: int,
        cand_path: Path,
        is_baseline: bool = False,
        delete_after: bool = True,
    ) -> None:
        evicted = self.queue.push(
            EvalJob(
                iteration=int(iteration),
                cand_path=str(cand_path),
                is_baseline=bool(is_baseline),
                delete_after=bool(delete_after),
            )
        )
        if evicted is not None:
            if evicted.delete_after:
                self._safe_unlink(evicted.cand_path)
            self.log_fn(
                f"  [AsyncEval] LIFO queue full ({self.queue.maxlen}) -> dropped oldest candidate it={evicted.iteration}"
            )

    def get_best_s3_score(self) -> float:
        with self._state_lock:
            return self.best_s3_score

    def get_best_overall_score(self) -> float:
        with self._state_lock:
            return self.best_overall_score

    def _coordinator_loop(self) -> None:
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None
        while True:
            job = self.queue.pop_latest()
            if job is None:
                break
            try:
                req = {
                    "cmd": "eval",
                    "iteration": job.iteration,
                    "cand_path": job.cand_path,
                    "is_baseline": job.is_baseline,
                    "delete_after": job.delete_after,
                }
                self._proc.stdin.write(json.dumps(req) + "\n")
                self._proc.stdin.flush()

                res: dict[str, Any] | None = None
                for line in self._proc.stdout:
                    s = line.strip()
                    if s.startswith(RESULT_PREFIX):
                        res = json.loads(s[len(RESULT_PREFIX):])
                        break
                    if s:
                        self.log_fn(f"  [AsyncEval] {s}")

                if res is None:
                    self.log_fn(f"  [AsyncEval][ERR] Worker terminated unexpectedly on it={job.iteration}")
                    break
                self._handle_result(res)
            except Exception as exc:
                self.log_fn(f"  [AsyncEval][ERR] Coordinator error on it={job.iteration}: {exc}")
            finally:
                self.queue.mark_done()

    def _handle_result(self, res: dict[str, Any]) -> None:
        it = int(res["iteration"])
        vs_mid = float(res["vs_mid"])
        mid_lbl = str(res["mid_label"])
        vs_s3 = float(res["vs_s3"])
        overall = float(res["overall"])
        vs_b = res.get("vs_best")
        promoted = bool(res.get("promoted", False))
        champion = bool(res.get("champion", False))
        sec = float(res.get("sec", 0.0))
        n_g = int(res.get("eval_games", 0))
        best_s3 = float(res.get("best_s3_score", self.best_s3_score))
        best_ov = float(res.get("best_overall_score", self.best_overall_score))

        with self._state_lock:
            self.best_s3_score = max(self.best_s3_score, best_s3)
            self.best_overall_score = max(self.best_overall_score, best_ov)

        osr_mid = res.get("osr_k2_mid", res.get("osr_mid"))
        osr_s3 = res.get("osr_k2_s3", res.get("osr_s3"))
        osr_b = res.get("osr_k2_best", res.get("osr_best"))
        selo_mid = res.get("safe_elo_mid")
        selo_s3 = res.get("safe_elo_s3")
        selo_b = res.get("safe_elo_best")
        mid_osr_s = (
            f"(k2={float(osr_mid):4.1f}%,sElo={float(selo_mid):+4.0f})"
            if (osr_mid is not None and selo_mid is not None)
            else (f"(k2={float(osr_mid):4.1f}%)" if osr_mid is not None else "")
        )
        s3_osr_s = (
            f"(k2={float(osr_s3):4.1f}%,sElo={float(selo_s3):+4.0f})"
            if (osr_s3 is not None and selo_s3 is not None)
            else (f"(k2={float(osr_s3):4.1f}%)" if osr_s3 is not None else "")
        )

        if res.get("is_baseline"):
            self.log_fn(
                f"  [AsyncEval it=00 BASELINE ({n_g}g, {sec:.1f}s)] "
                f"vs{mid_lbl}={vs_mid:5.1f}%{mid_osr_s} | vsS3={vs_s3:5.1f}%{s3_osr_s} | overall_k2={overall:5.1f}%"
            )
        else:
            tags = ""
            if promoted:
                tags += " *PROMOTED*"
            if champion:
                tags += " *CHAMP*"
            b_osr_s = (
                f"(k2={float(osr_b):4.1f}%,sElo={float(selo_b):+4.0f})"
                if (osr_b is not None and selo_b is not None)
                else ""
            )
            vs_b_str = f" vsBest={float(vs_b):5.1f}%{b_osr_s}" if vs_b is not None else ""
            self.log_fn(
                f"  [AsyncEval it={it:02d} ({n_g}g, {sec:.1f}s, q={self.queue.qsize()})] "
                f"vs{mid_lbl}={vs_mid:5.1f}%{mid_osr_s} | vsS3={vs_s3:5.1f}%{s3_osr_s} | overall_k2={overall:5.1f}% |{vs_b_str}{tags}"
            )

        with self.eval_csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    it,
                    n_g,
                    f"{sec:.1f}",
                    f"{vs_mid:.2f}",
                    f"{vs_s3:.2f}",
                    f"{overall:.2f}",
                    "" if vs_b is None else f"{float(vs_b):.2f}",
                    int(promoted),
                    int(champion),
                    mid_lbl,
                ]
            )

    def flush_and_close(self, timeout: float = 600.0, drain_all: bool = False) -> None:
        if not drain_all:
            dropped = self.queue.drop_all_except_newest()
            for job in dropped:
                if job.delete_after:
                    self._safe_unlink(job.cand_path)
            if dropped:
                its = ", ".join(str(j.iteration) for j in dropped)
                self.log_fn(
                    f"  [AsyncEval] Shutdown fast-flush: dropped stale queued candidate(s) it=[{its}], "
                    f"finishing only in-flight + newest."
                )
        self.queue.wait_until_idle()
        self.queue.close()
        self._coord_thread.join(timeout=timeout)
        try:
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            self._proc.wait(timeout=5.0)


# --------------------------------------------------------------------------- #
# Worker subprocess entry point (`python -m src.nhex.train.async_eval`)
# --------------------------------------------------------------------------- #
def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    import torch

    tmp = target_path.with_name(f".{target_path.stem}.tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(target_path)


def _worker_main() -> None:
    p = argparse.ArgumentParser(description="Persistent async evaluator worker")
    p.add_argument("--run-dir", type=str, required=True)
    p.add_argument("--best-ckpt", type=str, required=True)
    p.add_argument("--anchor-checkpoint", type=str, default="")
    p.add_argument("--eval-games", type=int, default=64)
    p.add_argument("--eval-sims", type=int, default=24)
    p.add_argument("--max-considered", type=int, default=12)
    p.add_argument("--promote-threshold", type=float, default=0.51)
    p.add_argument("--initial-best-s3", type=float, default=0.0)
    p.add_argument("--initial-best-overall", type=float, default=0.0)
    p.add_argument("--no-cuda-graphs", action="store_true")
    args = p.parse_args()

    import torch
    from ..bots.arena import play_match_batched
    from ..bots.heuristic_bot import SearchBot
    from ..bots.neural_bot import EndgameSolverWrapper, GumbelMCTSBot, load_hex_hybrid_checkpoint
    from ..models.compat import engine_metadata
    from ..models.hex_hybrid_net import HexHybridNet

    # Restrict PyTorch CPU threads in worker too
    n_thr = int(os.environ.get("NUMBA_NUM_THREADS", "2"))
    torch.set_num_threads(max(1, n_thr))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.run_dir)
    best_ckpt_path = Path(args.best_ckpt)
    use_cg = (not args.no_cuda_graphs) and (device.type == "cuda")
    # Cap CUDA Graph buckets tightly to eval_games (saves VRAM!)
    eval_buckets = tuple(b for b in (1, 4, 8, 16, 32, 64, 128) if b <= max(64, args.eval_games))

    # Load initial best.pt -> gives model_config + best_sd on CPU
    best_model_init, best_ckpt = load_hex_hybrid_checkpoint(best_ckpt_path, device=device, verify=True)
    model_config = dict(best_ckpt.get("model_config", {}))
    model_config["arch_version"] = best_model_init.arch_version
    best_sd_cpu = {k: v.detach().cpu().clone() for k, v in best_ckpt["model_state_dict"].items()}

    # 2 GPU slots: cand_model + opp_model (opp_model reuses GPU slot for best & same-arch anchor!)
    cand_model = HexHybridNet(**model_config).to(device)
    cand_model.load_state_dict(best_sd_cpu)
    cand_model.eval()
    opp_model = best_model_init
    opp_model.eval()

    if use_cg:
        cand_model.enable_cuda_graphs(buckets=eval_buckets)
        opp_model.enable_cuda_graphs(buckets=eval_buckets)

    # Optional frozen anchor checkpoint (replaces SearchBot d=2!)
    anchor_sd_cpu: dict[str, torch.Tensor] | None = None
    anchor_model_separate: HexHybridNet | None = None
    anchor_label = "S2"
    if args.anchor_checkpoint:
        anc_path = Path(args.anchor_checkpoint)
        anc_model, anc_ckpt = load_hex_hybrid_checkpoint(anc_path, device=device, verify=True)
        anc_cfg = dict(anc_ckpt.get("model_config", {}))
        anc_cfg["arch_version"] = anc_model.arch_version
        anchor_label = "Anchor"
        if anc_cfg == model_config:
            # Exact same architecture -> reuse opp_model GPU slot (0 MB extra VRAM!)
            anchor_sd_cpu = {k: v.detach().cpu().clone() for k, v in anc_ckpt["model_state_dict"].items()}
            del anc_model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            # Different architecture (e.g. v2 anchor evaluating a v3 training run) -> own lightweight slot
            anchor_model_separate = anc_model
            anchor_model_separate.eval()
            if use_cg:
                anchor_model_separate.enable_cuda_graphs(buckets=eval_buckets)

    best_s3_score = float(args.initial_best_s3)
    best_overall_score = float(args.initial_best_overall)
    s2_bot = SearchBot(depth=2, beam_width=10)
    s3_bot = SearchBot(depth=3, beam_width=8)

    print(
        f"Worker ready on {device} (threads={n_thr}, eval={args.eval_games}g@{args.eval_sims}s, "
        f"mid={anchor_label}, reused_anchor_slot={anchor_sd_cpu is not None})",
        flush=True,
    )
    print(READY_LINE, flush=True)

    for raw in sys.stdin:
        s = raw.strip()
        if not s:
            continue
        req = json.loads(s)
        if req.get("cmd") == "quit":
            break
        if req.get("cmd") != "eval":
            continue

        t0 = time.perf_counter()
        it = int(req["iteration"])
        cand_path = Path(req["cand_path"])
        is_baseline = bool(req.get("is_baseline", False))
        delete_after = bool(req.get("delete_after", True))

        ckpt = torch.load(cand_path, map_location="cpu", weights_only=False)
        cand_sd_cpu = ckpt["model_state_dict"]
        # In-place load into CUDA-Graphed cand_model (preserves tensor addresses!)
        cand_model.load_state_dict(cand_sd_cpu, strict=True)
        cand_model.eval()

        cand_bot = EndgameSolverWrapper(
            GumbelMCTSBot(
                cand_model,
                device=device,
                num_simulations=args.eval_sims,
                max_considered_actions=args.max_considered,
                name=f"AZ-it{it}",
            ),
            name=f"AZ-it{it}+S",
        )

        # 1. vs Anchor checkpoint (if configured) OR SearchBot(d=2)
        if anchor_sd_cpu is not None:
            opp_model.load_state_dict(anchor_sd_cpu, strict=True)
            opp_model.eval()
            anc_bot = EndgameSolverWrapper(
                GumbelMCTSBot(opp_model, device=device, num_simulations=args.eval_sims, max_considered_actions=args.max_considered, name="Anchor"),
                name="Anchor+S",
            )
            r_mid = play_match_batched(cand_bot, anc_bot, n_games=args.eval_games, seed=9500)
        elif anchor_model_separate is not None:
            anc_bot = EndgameSolverWrapper(
                GumbelMCTSBot(anchor_model_separate, device=device, num_simulations=args.eval_sims, max_considered_actions=args.max_considered, name="Anchor"),
                name="Anchor+S",
            )
            r_mid = play_match_batched(cand_bot, anc_bot, n_games=args.eval_games, seed=9500)
        else:
            r_mid = play_match_batched(cand_bot, s2_bot, n_games=args.eval_games, seed=9500)

        # 2. vs SearchBot(d=3)
        r_s3 = play_match_batched(cand_bot, s3_bot, n_games=args.eval_games, seed=9700)

        overall_score = 0.5 * (r_mid.osr_k2 + r_s3.osr_k2)

        # 3. vs Best (skipped for baseline iter 0)
        vs_best_pct: float | None = None
        osr_best_pct: float | None = None
        selo_best_val: float | None = None
        z_best_val: float | None = None
        promoted = False
        champion = False
        if is_baseline:
            best_s3_score = max(best_s3_score, r_s3.osr_k2)
            if overall_score > best_overall_score:
                best_overall_score = overall_score
                _atomic_torch_save(
                    {
                        "model_state_dict": cand_sd_cpu,
                        "model_config": model_config,
                        "engine_meta": engine_metadata(),
                        "iteration": it,
                        "vs_mid": r_mid.score_a * 100.0,
                        "osr_k2_mid": r_mid.osr_k2 * 100.0,
                        "safe_elo_mid": r_mid.safe_elo_95,
                        "mid_label": anchor_label,
                        "vs_s3": r_s3.score_a * 100.0,
                        "osr_k2_s3": r_s3.osr_k2 * 100.0,
                        "safe_elo_s3": r_s3.safe_elo_95,
                        "overall_k2": overall_score * 100.0,
                        "overall": 0.5 * (r_mid.score_a + r_s3.score_a) * 100.0,
                    },
                    run_dir / "champion_overall.pt",
                )
        else:
            opp_model.load_state_dict(best_sd_cpu, strict=True)
            opp_model.eval()
            best_bot = EndgameSolverWrapper(
                GumbelMCTSBot(opp_model, device=device, num_simulations=args.eval_sims, max_considered_actions=args.max_considered, name="AZ-best"),
                name="AZ-best+S",
            )
            r_b = play_match_batched(cand_bot, best_bot, n_games=args.eval_games, seed=9900 + it * 31)
            vs_best_pct = r_b.score_a * 100.0
            osr_best_pct = r_b.osr_k2 * 100.0
            selo_best_val = r_b.safe_elo_95
            z_best_val = r_b.penta_z

            if r_s3.osr_k2 > best_s3_score:
                best_s3_score = r_s3.osr_k2
                _atomic_torch_save(
                    {
                        "model_state_dict": cand_sd_cpu,
                        "model_config": model_config,
                        "engine_meta": engine_metadata(),
                        "iteration": it,
                        "vs_s3": r_s3.score_a * 100.0,
                        "osr_k2_s3": r_s3.osr_k2 * 100.0,
                        "safe_elo_s3": r_s3.safe_elo_95,
                    },
                    run_dir / "best_vs_s3.pt",
                )

            if overall_score > best_overall_score:
                best_overall_score = overall_score
                _atomic_torch_save(
                    {
                        "model_state_dict": cand_sd_cpu,
                        "model_config": model_config,
                        "engine_meta": engine_metadata(),
                        "iteration": it,
                        "vs_mid": r_mid.score_a * 100.0,
                        "osr_k2_mid": r_mid.osr_k2 * 100.0,
                        "safe_elo_mid": r_mid.safe_elo_95,
                        "mid_label": anchor_label,
                        "vs_s3": r_s3.score_a * 100.0,
                        "osr_k2_s3": r_s3.osr_k2 * 100.0,
                        "safe_elo_s3": r_s3.safe_elo_95,
                        "overall_k2": overall_score * 100.0,
                        "overall": 0.5 * (r_mid.score_a + r_s3.score_a) * 100.0,
                    },
                    run_dir / "champion_overall.pt",
                )
                champion = True

            if r_b.score_a >= args.promote_threshold:
                best_sd_cpu = {k: v.detach().cpu().clone() for k, v in cand_sd_cpu.items()}
                _atomic_torch_save(
                    {
                        "model_state_dict": best_sd_cpu,
                        "model_config": model_config,
                        "engine_meta": engine_metadata(),
                        "iteration": it,
                        "vs_mid": r_mid.score_a * 100.0,
                        "osr_k2_mid": r_mid.osr_k2 * 100.0,
                        "safe_elo_mid": r_mid.safe_elo_95,
                        "mid_label": anchor_label,
                        "vs_s3": r_s3.score_a * 100.0,
                        "osr_k2_s3": r_s3.osr_k2 * 100.0,
                        "safe_elo_s3": r_s3.safe_elo_95,
                        "overall_k2": overall_score * 100.0,
                        "overall": 0.5 * (r_mid.score_a + r_s3.score_a) * 100.0,
                    },
                    best_ckpt_path,
                )
                promoted = True

        if delete_after:
            try:
                cand_path.unlink(missing_ok=True)
            except OSError:
                pass

        out = {
            "iteration": it,
            "is_baseline": is_baseline,
            "eval_games": args.eval_games,
            "sec": round(time.perf_counter() - t0, 1),
            "vs_mid": round(r_mid.score_a * 100.0, 2),
            "osr_k2_mid": round(r_mid.osr_k2 * 100.0, 2),
            "safe_elo_mid": round(r_mid.safe_elo_95, 1),
            "mid_label": anchor_label,
            "vs_s3": round(r_s3.score_a * 100.0, 2),
            "osr_k2_s3": round(r_s3.osr_k2 * 100.0, 2),
            "safe_elo_s3": round(r_s3.safe_elo_95, 1),
            "overall": round(overall_score * 100.0, 2),
            "vs_best": None if vs_best_pct is None else round(vs_best_pct, 2),
            "osr_k2_best": None if osr_best_pct is None else round(osr_best_pct, 2),
            "safe_elo_best": None if selo_best_val is None else round(selo_best_val, 1),
            "z_best": None if z_best_val is None else round(z_best_val, 2),
            "promoted": promoted,
            "champion": champion,
            "best_s3_score": float(best_s3_score),
            "best_overall_score": float(best_overall_score),
        }
        print(RESULT_PREFIX + json.dumps(out), flush=True)


if __name__ == "__main__":
    _worker_main()
