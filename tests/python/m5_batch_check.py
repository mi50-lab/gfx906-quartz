"""Compare NemoChonk pairs with solo runs, including prompt reuse after a yield or stop."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def generate(args):
    sys.path.insert(0, str(ROOT / "quartz/server"))
    import quartz_server as q

    engine = q.Engine(args.lib, args.model, 8192)
    results = {}
    for mode in ("greedy", "seeded", "stop"):
        prompts = [engine.tokenize(f"{mode} {topic}. " + (topic + " ") * 400 + "Write a story.\n")
                   for topic in ("garden", "train")]
        limits = (32, 64) if mode == "greedy" else (64, 32)
        ids, requests, handles = [[], []], [], [0, 0]

        def submit(j):
            prompt = prompts[j]
            req = q.QzReqC()
            req.prompt = (ctypes.c_int32 * len(prompt))(*prompt)
            req.n_prompt, req.max_new = len(prompt), limits[j]
            if mode == "seeded":
                smp = q.QzSampling(.7, 32, .9, .02, 1, 234 + j, 4)
                smp.order[:4] = [2, 3, 4, 7]
                req.smp = ctypes.pointer(smp)

            def emit(_, tokens, n):
                ids[j].extend(tokens[:n])
                if j == 0 and len(ids[j]) == 4:
                    submit(1)  # force a join during decode, independent of host timing
                return not (mode == "stop" and j == 1 and len(ids[j]) == 12)

            req.cb = q.EMIT_CB(emit)
            requests.append(req)  # keep callbacks alive through both waits
            handles[j] = engine.L.qz_submit(engine.ctx, ctypes.byref(req))

        submit(0)
        for j in range(2):
            st = q.QzStats()
            stopped = mode == "stop" and j == 1
            if (engine.L.qz_wait(engine.ctx, handles[j], ctypes.byref(st)) or
                    st.stop != (3 if stopped else 0) or len(ids[j]) != (12 if stopped else limits[j])):
                raise RuntimeError(f"{mode} stream {j}: stop {st.stop}, {len(ids[j])} tokens")

        cached = []
        for j in ((0, 1) if mode == "greedy" else (1, 0)):
            follow = list(prompts[j])
            if mode == "stop" and j == 1:  # the refused token never reached the client
                turn = engine.tokenize("\nContinue the story.")
                if turn[0] == ids[j][-1]:
                    turn = engine.tokenize("Please continue the story.")
                follow += ids[j][:-1] + turn
            _, _, st, finish = engine.generate(follow, 1, lambda _: True, ignore_eos=True)
            if finish == "error" or st.n_cached != len(prompts[j]) - 1:
                raise AssertionError(f"{mode} stream {j}: {st.n_cached} cached, expected {len(prompts[j]) - 1}")
            cached.append(st.n_cached)
        results[mode] = ids, cached
    args.output.write_text(json.dumps(results))


def compare(args, tmp):
    runs = []
    for flag in ("0", "1"):
        out = tmp / f"{flag}.json"
        proc = subprocess.run([sys.executable, __file__, args.model, "--lib", args.lib, "--output", str(out)],
                              env=dict(os.environ, QZ_SCHED_LOG="1", QZ_SCHED_BATCH=flag),
                              stderr=subprocess.PIPE, text=True)
        sys.stderr.write(proc.stderr)
        proc.check_returncode()
        batches = re.findall(r"batch S=2 \(mistral5 .*?, (\d+) rounds \((\d+) in enters\)", proc.stderr)
        if len(batches) != 3 * int(flag) or any(int(r) <= int(t) for r, t in batches):
            raise AssertionError(f"batch={flag}: unexpected rounds {batches}")
        runs.append(json.loads(out.read_text()))
    for mode, expected in runs[0].items():
        if runs[1][mode] != expected:
            raise AssertionError(f"{mode}: pair differs from solo")
        print(f"{mode}: both streams matched, {expected[1]} rows cached")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--lib", default=str(ROOT / "build/bin/libquartz.so"))
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.output:
        generate(args)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            compare(args, Path(tmp))
