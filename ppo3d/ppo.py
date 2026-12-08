"""
PPO for the 3D rescue drone, with parallel environments and a difficulty curriculum.

What changed from the earlier 2D REINFORCE baseline, and why:

  batch size        1 episode -> N_ENVS * ROLLOUT steps. One episode per update is
                    the single largest source of gradient noise in the old loop.

  advantage         normalised returns within one episode -> GAE(lambda) against a
                    learned critic, normalised across the whole batch. Per-episode
                    normalisation forces the mean advantage to exactly zero every
                    episode, so a crashed episode still reinforces its least-bad half,
                    and because returns correlate with time index it systematically
                    favours late actions over early ones.

  objective         plain -(1/T) * G @ logp -> clipped surrogate, so a batch can be
                    reused for several epochs instead of one gradient step.

  terminal bonus    +100000 -> +50. With per-episode normalisation a bonus that large
                    turns the return vector into a step function: every shaping reward
                    is numerically annihilated, and the policy only ever learns
                    "the last action was good". The geodesic shaping is what should
                    carry the signal.

  returns           O(n^2) double loop -> single backward pass.
"""
import csv
import os
import time

import numpy as np
import torch
from torch import nn

from policy import ActorCritic, RunningNorm
from vecenv import VecEnv


def _save(obj, path, tries=5):
    """Atomic, retried checkpoint write.

    A plain torch.save killed the v3 run at 4.0M steps: Windows error 1224, the
    file still memory-mapped by another process (antivirus or the indexer scanning
    the previous save). Write to a temp file and swap it in; on repeated failure
    warn and keep training -- a missed checkpoint is cheaper than a dead run.
    """
    tmp = path + ".tmp"
    for k in range(tries):
        try:
            torch.save(obj, tmp)
            os.replace(tmp, path)
            return True
        except (RuntimeError, OSError) as e:
            err = e
            time.sleep(1.0 + k)
    print(f"  !! could not save {path}: {err}", flush=True)
    return False


# --------------------------------------------------------------------- ppo
class PPO:
    def __init__(self, obs_dim, act_dim, device="cpu", lr=3e-4, gamma=0.99, lam=0.95,
                 # ent_coef was 0.012; once successes got rare at difficulty 0.65+
                 # the bonus outweighed the policy gradient and the noise kept growing.
                 clip=0.2, epochs=10, minibatches=8, vf_coef=0.5, ent_coef=0.003,
                 max_grad_norm=0.5, target_kl=0.025, map_shape=None):
        self.device = torch.device(device)
        self.net = ActorCritic(obs_dim, act_dim, map_shape=map_shape).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.minibatches = epochs, minibatches
        self.vf_coef, self.ent_coef = vf_coef, ent_coef
        self.max_grad_norm, self.target_kl = max_grad_norm, target_kl

    # ---- GAE ----
    def gae(self, rew, val, done, bootstrap, last_val):
        """
        rew/val/done: (T, N). `bootstrap` is (T, N) and marks steps that ended by
        timeout rather than by success or a crash -- those DO get a bootstrapped
        value, because the episode was cut off, not finished.
        """
        T, N = rew.shape
        adv = np.zeros((T, N), np.float32)
        gae = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nxt = last_val if t == T - 1 else val[t + 1]
            nonterm = 1.0 - done[t]
            # a truncated episode is bootstrapped from its own final observation
            target = rew[t] + self.gamma * (nxt * nonterm + bootstrap[t])
            delta = target - val[t]
            gae = delta + self.gamma * self.lam * nonterm * gae
            adv[t] = gae
        return adv, adv + val

    # ---- update ----
    def update(self, obs, act, logp_old, adv, ret):
        obs = torch.as_tensor(obs, device=self.device)
        act = torch.as_tensor(act, device=self.device)
        logp_old = torch.as_tensor(logp_old, device=self.device)
        adv = torch.as_tensor(adv, device=self.device)
        ret = torch.as_tensor(ret, device=self.device)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)      # across the whole batch

        n = obs.shape[0]
        mb = max(n // self.minibatches, 1)
        stats = {"pi": 0.0, "vf": 0.0, "ent": 0.0, "clipfrac": 0.0, "n": 0}
        kl = 0.0
        stop = False
        # Early stop on the KL of the CURRENT policy from the rollout policy,
        # checked on every minibatch BEFORE its step, and the step is skipped when
        # it is over 1.5 x target (the Stable-Baselines3 rule).
        # It used to compare the running MEAN of every minibatch's KL since the
        # update began -- first-epoch values near zero included -- and only at the
        # end of an epoch. That lags the true divergence badly: the logged mean
        # sat above target at median, and in ~2% of iterations the policy jumped
        # KL > 0.2 (1.08 once) in one update, which is what the collapses at
        # difficulty 1.0 looked like.
        for _ in range(self.epochs):
            for idx in torch.randperm(n, device=self.device).split(mb):
                logp, ent, v = self.net.evaluate(obs[idx], act[idx])
                log_ratio = logp - logp_old[idx]
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    kl = ((ratio - 1) - log_ratio).mean().item()
                if kl > 1.5 * self.target_kl:
                    stop = True
                    break
                a = adv[idx]
                pi_loss = -torch.min(ratio * a,
                                     torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a).mean()
                vf_loss = ((v - ret[idx]) ** 2).mean()
                ent_loss = ent.mean()
                loss = pi_loss + self.vf_coef * vf_loss - self.ent_coef * ent_loss

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.opt.step()

                stats["pi"] += pi_loss.item(); stats["vf"] += vf_loss.item()
                stats["ent"] += ent_loss.item()
                stats["clipfrac"] += ((ratio - 1).abs() > self.clip).float().mean().item()
                stats["n"] += 1
            if stop:
                break
        k = max(stats["n"], 1)
        out = {m: stats[m] / k for m in ("pi", "vf", "ent", "clipfrac")}
        # "kl" is now the LAST measured divergence from the rollout policy, not
        # a running mean, so it is not comparable with logs from before this fix.
        out["kl"] = kl
        out["mb_steps"] = stats["n"]
        if stats["n"] == 0:      # stopped on the first minibatch: entropy still needed
            with torch.no_grad():
                out["ent"] = self.net.dist(obs[:mb]).entropy().sum(-1).mean().item()
        return out


# --------------------------------------------------------------------- training
def train(scene="aperture_field", action_mode="vel", n_envs=6, rollout=256,
          total_steps=3_000_000, pool_size=16, seed=0, device="cpu",
          curriculum=(0.0, 0.35, 0.7, 1.0), promote_at=0.55, promote_window=40,
          demote_at=0.08, stage_cooldown=40, restore_frac=0.3,
          out_dir=".", resume=None, log_name="training_log.csv", sensor="v1",
          aux_frac=0.0, eval_every=0, eval_eps=16, restore=True, lr=3e-4,
          env_kw=None, shield=None):
    """eval_every > 0: every that many steps, fly a fixed set of episodes with the
    noise off on layouts that neither training nor evaluate.py uses (worker seeds
    300+), at full difficulty, and keep the best as ppo3d_<scene>_best_eval.pt.
    The per-stage best_s* files are chosen by noisy 40-episode training windows,
    which picked lucky windows (0.65 against a true ~0.37 in scattered_debris).

    restore=False turns off collapse-restore and demotion: the run stays where it
    is and checkpoint choice is left to the periodic evaluation."""

    specs = [dict(scene=scene, action_mode=action_mode, difficulty=curriculum[0],
                  pool_size=pool_size, seed=seed * 1000 + i, sensor=sensor,
                  aux_frac=aux_frac, **(env_kw or {}), **(shield or {}))
             for i in range(n_envs)]     # env_kw is training only; the held-out check keeps
                                         # defaults except the safety filter (controller)
    venv = VecEnv(specs)
    agent = PPO(venv.obs_dim, venv.act_dim, device=device, map_shape=venv.map_shape, lr=lr)

    def _set_lr():
        # Adam.load_state_dict restores the lr saved in the checkpoint; re-apply ours.
        for g in agent.opt.param_groups:
            g["lr"] = lr
    norm = RunningNorm(venv.vec_dim)

    stage0, step0 = 0, 0
    if resume and os.path.exists(resume):
        # weights_only=False: the checkpoint holds the obs normaliser's numpy arrays,
        # which torch>=2.6's weights-only loader rejects. Same as train.py watch.
        ck = torch.load(resume, map_location=device, weights_only=False)
        if ck.get("sensor", "v1") != sensor:
            venv.close()
            raise ValueError(f"{resume} was trained with sensor {ck.get('sensor', 'v1')!r}, "
                             f"not {sensor!r}; pass --sensor {ck.get('sensor', 'v1')}")
        agent.net.load_state_dict(ck["net"])
        norm.load_state_dict(ck["norm"])
        if "opt" in ck:
            agent.opt.load_state_dict(ck["opt"])
            _set_lr()
        stage0, step0 = ck.get("stage", 0), ck.get("step", 0)
        stage0 = min(stage0, len(curriculum) - 1)
        # The workers were built at curriculum[0]. Without this they would train at
        # difficulty 0 while the log reports curriculum[stage0].
        if stage0 > 0:
            venv.set_difficulty(curriculum[stage0])
        print(f"resumed from {resume} at {step0:,} steps, stage {stage0} "
              f"(difficulty {curriculum[stage0]:.2f})")

    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, log_name)
    mode = "a" if (resume and os.path.exists(log_path)) else "w"
    log = open(log_path, mode, newline="", buffering=1)
    writer = csv.writer(log)
    if mode == "w":
        writer.writerow(["episode", "outcome", "length", "closest"])
    prog_path = os.path.join(out_dir, "progress.csv")
    plog = open(prog_path, mode, newline="", buffering=1)
    pwriter = csv.writer(plog)
    if mode == "w":
        pwriter.writerow(["step", "iter", "difficulty", "success", "crash", "timeout",
                          "ep_return", "ep_len", "progress", "entropy", "kl", "vf", "sps"])

    # ---- best checkpoint per curriculum stage, and rollback on demotion.
    # Training at a stage it cannot yet solve makes the policy worse at the stages
    # below it: twice it left 0.65 at ~55% success, failed at 0.75, and came back to
    # 0.65 at 3-5%. The rolling checkpoint had already overwritten the good policy.
    # So keep the best policy seen at each stage (by success over the promotion
    # window), and on demotion reload the best one for the stage it drops back to.
    # A stage whose best already met the promotion bar is never demoted from:
    # a collapse there (success below restore_frac of that best) restores the
    # stage's own best and stays.
    def _best_path(s):
        return os.path.join(out_dir, f"ppo3d_{scene}_best_s{s}.pt")

    def _snapshot(s, step, rate=None):
        d = {"net": agent.net.state_dict(), "opt": agent.opt.state_dict(),
             "norm": norm.state_dict(), "stage": s, "step": step, "sensor": sensor}
        if rate is not None:
            d["best_rate"] = rate
        return d

    best_rate = {}
    for s in range(len(curriculum)):
        if os.path.exists(_best_path(s)):
            best_rate[s] = torch.load(_best_path(s), map_location="cpu",
                                      weights_only=False).get("best_rate", 0.0)

    eval_venv, best_eval, next_eval = None, -1.0, step0
    if eval_every > 0:
        eval_venv = VecEnv([dict(scene=scene, action_mode=action_mode,
                                 difficulty=curriculum[-1], pool_size=eval_eps,
                                 seed=300 + i, sensor=sensor, **(shield or {}))
                                for i in range(n_envs)])    # the controller's safety filter applies here too
        elog = open(os.path.join(out_dir, "eval_progress.csv"), mode, newline="", buffering=1)
        ewriter = csv.writer(elog)
        if mode == "w":
            ewriter.writerow(["step", "success", "crash", "timeout", "n"])
        best_eval_path = os.path.join(out_dir, f"ppo3d_{scene}_best_eval.pt")
        if os.path.exists(best_eval_path):
            best_eval = torch.load(best_eval_path, map_location="cpu",
                                   weights_only=False).get("eval_rate", -1.0)

    def _greedy_eval():
        obs_e = eval_venv.eval_reset(eval_eps)
        active = np.ones(eval_venv.n, bool)
        outs = []
        while active.any():
            idx = np.flatnonzero(active)
            with torch.no_grad():
                a = agent.net.act_greedy(torch.as_tensor(norm(obs_e[idx]),
                                                         device=agent.device)).cpu().numpy()
            for i, (o, out, fin) in zip(idx, eval_venv.eval_step(idx, a)):
                obs_e[i] = o
                if out is not None:
                    outs.append(out)
                if fin:
                    active[i] = False
        return outs

    def _maybe_eval(force=False):
        nonlocal best_eval, next_eval
        if eval_venv is None or (step_count < next_eval and not force):
            return
        next_eval = step_count + eval_every
        te = time.time()
        outs = _greedy_eval()
        n = len(outs)
        rate = outs.count("success") / n
        ewriter.writerow([step_count, f"{rate:.4f}", f"{outs.count('crash') / n:.4f}",
                          f"{outs.count('timeout') / n:.4f}", n])
        tag = ""
        if rate > best_eval:
            best_eval = rate
            d = _snapshot(stage, step_count)
            d["eval_rate"] = rate
            _save(d, best_eval_path)
            tag = "  <- new best_eval"
        print(f"  == eval at {step_count:,}: success {rate:.3f} over {n} episodes "
              f"(noise off, held-out layouts, {time.time() - te:.0f}s){tag}", flush=True)

    stage = stage0
    restores = 0
    recent = []
    its_here = 0
    episodes = 0
    ep_ret = np.zeros(n_envs, np.float32)
    ep_len = np.zeros(n_envs, np.int32)

    obs = venv.reset()
    norm.update(obs)
    obs_n = norm(obs)
    step_count = step0
    t_start = time.time()
    it = 0
    _maybe_eval(force=True)          # the starting policy is a candidate too

    T, N = rollout, n_envs
    while step_count < total_steps:
        it += 1
        b_obs = np.zeros((T, N, venv.obs_dim), np.float32)
        b_act = np.zeros((T, N, venv.act_dim), np.float32)
        b_logp = np.zeros((T, N), np.float32)
        b_val = np.zeros((T, N), np.float32)
        b_rew = np.zeros((T, N), np.float32)
        b_done = np.zeros((T, N), np.float32)
        b_boot = np.zeros((T, N), np.float32)
        done_info = []
        n_aux = 0

        t0 = time.time()
        for t in range(T):
            with torch.no_grad():
                ot = torch.as_tensor(obs_n, device=agent.device)
                a, lp, v = agent.net.act(ot)
            a_np = a.cpu().numpy()
            nxt, rew, done, infos = venv.step(a_np)

            b_obs[t], b_act[t], b_logp[t] = obs_n, a_np, lp.cpu().numpy()
            b_val[t], b_rew[t], b_done[t] = v.cpu().numpy(), rew, done.astype(np.float32)

            ep_ret += rew
            ep_len += 1
            for i, (d, inf) in enumerate(zip(done, infos)):
                if not d:
                    continue
                # truncation bootstrap: value of the observation the episode was cut at
                if inf["outcome"] == "timeout":
                    with torch.no_grad():
                        fo = torch.as_tensor(norm(inf["final_obs"])[None], device=agent.device)
                        b_boot[t, i] = agent.net.critic(fo).squeeze().item()
                episodes += 1
                aux = bool(inf.get("aux", False))
                writer.writerow([episodes, ("aux_" if aux else "") + inf["outcome"],
                                 int(ep_len[i]), f"{inf['closest']:.4f}"])
                if aux:
                    n_aux += 1
                else:
                    # Practice starts (aux_frac) are easier than the real task, so
                    # they are kept out of every success statistic: the printout,
                    # promotion, best checkpoints and collapse detection.
                    done_info.append((inf["outcome"], float(ep_ret[i]), int(ep_len[i]),
                                      float(inf["progress"])))
                    recent.append(1.0 if inf["outcome"] == "success" else 0.0)
                ep_ret[i] = 0.0
                ep_len[i] = 0

            norm.update(nxt)
            obs_n = norm(nxt)
            step_count += N

        with torch.no_grad():
            last_val = agent.net.critic(
                torch.as_tensor(obs_n, device=agent.device)).squeeze(-1).cpu().numpy()
        collect_s = time.time() - t0

        adv, ret = agent.gae(b_rew, b_val, b_done, b_boot, last_val)
        stats = agent.update(b_obs.reshape(T * N, -1), b_act.reshape(T * N, -1),
                             b_logp.reshape(-1), adv.reshape(-1), ret.reshape(-1))

        # ---- report
        if done_info:
            outs = [d[0] for d in done_info]
            succ = outs.count("success") / len(outs)
            crash = outs.count("crash") / len(outs)
            tout = outs.count("timeout") / len(outs)
            mret = float(np.mean([d[1] for d in done_info]))
            mlen = float(np.mean([d[2] for d in done_info]))
            mprog = float(np.mean([d[3] for d in done_info]))
        else:
            succ = crash = tout = mret = mlen = mprog = float("nan")
        sps = T * N / max(collect_s, 1e-6)
        pwriter.writerow([step_count, it, f"{curriculum[stage]:.2f}", f"{succ:.3f}",
                          f"{crash:.3f}", f"{tout:.3f}", f"{mret:.2f}", f"{mlen:.0f}",
                          f"{mprog:.3f}", f"{stats['ent']:.3f}", f"{stats['kl']:.4f}",
                          f"{stats['vf']:.3f}", f"{sps:.0f}"])
        print(f"it {it:4d} | {step_count/1e3:7.0f}k | diff {curriculum[stage]:.2f} | "
              f"succ {succ:5.2f} crash {crash:5.2f} | ret {mret:8.2f} | prog {mprog:5.2f} | "
              f"ent {stats['ent']:6.3f} kl {stats['kl']:.4f} upd {stats['mb_steps']:2d} "
              f"aux {n_aux:2d} | "
              f"{sps:5.0f} sps", flush=True)

        # ---- curriculum: promote when solved, DEMOTE when a promotion was premature.
        # A ratchet-only curriculum strands the policy: it promotes on a lucky streak,
        # fails at the new level, and has no way back. Entropy then decays while
        # success sits at zero and it converges on a non-solution.
        recent = recent[-promote_window:]
        its_here += 1
        if len(recent) >= promote_window:
            rate = float(np.mean(recent))
            if rate > best_rate.get(stage, -1.0):
                best_rate[stage] = rate
                _save(_snapshot(stage, step_count, rate), _best_path(stage))
        if len(recent) >= promote_window and its_here >= stage_cooldown:
            rate = float(np.mean(recent))
            if stage < len(curriculum) - 1 and rate >= promote_at:
                stage += 1
                print(f"  -> promote to difficulty {curriculum[stage]:.2f} "
                      f"(success {rate:.2f})", flush=True)
                venv.set_difficulty(curriculum[stage])
                recent, its_here = [], 0
            elif (restore and best_rate.get(stage, 0.0) >= promote_at
                  and os.path.exists(_best_path(stage))
                  and rate <= max(demote_at, restore_frac * best_rate[stage])):
                # This stage HAS been held at the promotion bar, so the failure is a
                # collapse, not a premature promotion. Restore this stage's best and
                # stay. Demoting instead threw the stage's learning away: in the v2 run
                # every collapse at 1.0 reloaded the 0.85 policy, which evaluates at
                # 43% at 1.0 against 51% for the best 1.0 policy (paired, p=0.003).
                restores += 1
                bk = torch.load(_best_path(stage), map_location=agent.device,
                                weights_only=False)
                agent.net.load_state_dict(bk["net"])
                agent.opt.load_state_dict(bk["opt"])
                _set_lr()
                norm.load_state_dict(bk["norm"])
                print(f"  <> collapse at difficulty {curriculum[stage]:.2f} "
                      f"(success {rate:.2f}): restored its best policy "
                      f"(success {bk['best_rate']:.2f} at {bk['step']:,} steps), "
                      f"restore #{restores}", flush=True)
                recent, its_here = [], 0
                obs = venv.reset()
                obs_n = norm(obs)
                ep_ret[:] = 0.0
                ep_len[:] = 0
            elif restore and stage > 0 and rate <= demote_at:
                stage -= 1
                print(f"  <- demote to difficulty {curriculum[stage]:.2f} "
                      f"(success {rate:.2f}, promotion was premature)", flush=True)
                if os.path.exists(_best_path(stage)):
                    bk = torch.load(_best_path(stage), map_location=agent.device,
                                    weights_only=False)
                    agent.net.load_state_dict(bk["net"])
                    agent.opt.load_state_dict(bk["opt"])
                    _set_lr()
                    norm.load_state_dict(bk["norm"])
                    print(f"     rolled back to best policy for {curriculum[stage]:.2f} "
                          f"(success {bk.get('best_rate', float('nan')):.2f} at "
                          f"{bk['step']:,} steps)", flush=True)
                venv.set_difficulty(curriculum[stage])
                recent, its_here = [], 0
                obs = venv.reset()
                obs_n = norm(obs)
                ep_ret[:] = 0.0
                ep_len[:] = 0

        if it % 10 == 0:
            _save(_snapshot(stage, step_count), os.path.join(out_dir, f"ppo3d_{scene}.pt"))
        _maybe_eval()

    _save(_snapshot(stage, step_count), os.path.join(out_dir, f"ppo3d_{scene}.pt"))
    if eval_venv is not None:
        if next_eval - eval_every < step_count:     # final policy not yet evaluated
            _maybe_eval(force=True)
        eval_venv.close()
        elog.close()
    venv.close()
    log.close()
    plog.close()
    print(f"done in {(time.time()-t_start)/60:.1f} min")
