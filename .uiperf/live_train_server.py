"""Studio's real server with a made-up training run that is already STEPS steps long and goes on at RATE steps a second. live_train_server.py RUN_PY [run.py args]; env LT_STEPS, LT_RATE, LT_RL=1 (GRPO numbers too), LT_STOP=n (no step after n, the run stays open)"""
import math, os, random, runpy, sys, threading, time
from pathlib import Path
def fake():
    N, R, RL = int(os.environ.get("LT_STEPS", 200)), float(os.environ.get("LT_RATE", 1)), os.environ.get("LT_RL") == "1"
    while not (m := sys.modules.get("core.training.training")) or not hasattr(m, "get_training_backend"): time.sleep(0.2)
    time.sleep(1); b = m.get_training_backend(); p = b._progress; rnd = random.Random(1); t0 = time.time()
    def add(s):
        loss = 2.5 * math.exp(-s / (N * 0.6 + 50)) + 0.4 + rnd.random() * 0.15; lr = 2e-4 * max(0.0, 1 - s / (2 * N + 500)); g = 0.3 + rnd.random() * 0.4
        if RL: b.rl_metric_history.append(dict(step=s, reward=rnd.random(), reward_std=rnd.random(), kl=rnd.random() / 10, completion_length=100 + rnd.random() * 50, rewards={"exact_match": rnd.random(), "xml_format": rnd.random(), "length_penalty": rnd.random()}))
        b.loss_history.append(loss); b.lr_history.append(lr); b.grad_norm_history.append(g); b.grad_norm_step_history.append(s)
        if s % 50 == 0: b.eval_loss_history.append(loss + 0.1); b.eval_step_history.append(s)
        b.step_history.append(s); p.step, p.loss, p.learning_rate, p.grad_norm, p.epoch, p.num_tokens = s, loss, lr, g, s / N, s * 2048
        p.elapsed_seconds, p.eta_seconds = s * 0.5, max(0.0, (2 * N + 500 - s) * 0.5)
        if RL: p.rl_metrics = {k: v for k, v in b.rl_metric_history[-1].items() if k != "step"}
    p.total_steps, p.is_training, p.status_message = 2 * N + 500, True, "Training"; b.eval_enabled = True; b.current_job_id = "job_live_1"
    for s in range(1, N + 1): add(s)
    print("LIVE RUN READY", N, flush=True); s = N; t0 = time.time()
    while True:
        time.sleep(min(1 / R, 0.25) if R else 5); due = N + int((time.time() - t0) * R)
        while s < min(due, int(os.environ.get("LT_STOP", 10**9))): s += 1; add(s)
threading.Thread(target=fake, daemon=True).start()
run = Path(sys.argv[1]).resolve(); sys.argv = sys.argv[1:]; sys.path.insert(0, str(run.parent)); runpy.run_path(str(run), run_name="__main__")
