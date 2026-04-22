"""Minimal valid time-trial training prototype with progress tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import deepracer_gym  # noqa: F401  # registers `deepracer-v0`
import gymnasium as gym
import numpy as np
import torch
import yaml
from gymnasium.wrappers import FlattenObservation, RecordEpisodeStatistics
from loguru import logger

from configs.reward_function import reward_function
from race_agent import RaceAgent
from src.utils import set_seed


BASE_DIR = Path(__file__).resolve().parent
HYPER_PARAMS_PATH = BASE_DIR / "configs" / "hyper_params.yaml"


def load_hyper_params(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


HPARAMS = load_hyper_params(HYPER_PARAMS_PATH)
SEED = int(HPARAMS["seed"])
ENVIRONMENT = str(HPARAMS["environment"])
TOTAL_STEPS = int(HPARAMS["total_steps"])
BATCH_SIZE = int(HPARAMS["batch_size"])
LEARNING_RATE = float(HPARAMS["learning_rate"])
GAMMA = float(HPARAMS["gamma"])
GAE_LAMBDA = float(HPARAMS["gae_lambda"])
PPO_EPOCHS = int(HPARAMS["ppo_epochs"])
MINIBATCH_SIZE = int(HPARAMS["minibatch_size"])
CLIP_EPS = float(HPARAMS["clip_eps"])
VALUE_COEF = float(HPARAMS["value_coef"])
ENTROPY_COEF = float(HPARAMS["entropy_coef"])
MAX_GRAD_NORM = float(HPARAMS["max_grad_norm"])
NORMALIZE_ADVANTAGE = bool(HPARAMS["normalize_advantage"])
DECAY_LR_AND_CLIP = bool(HPARAMS.get("decay_lr_and_clip", True))
MIN_LEARNING_RATE = float(HPARAMS.get("min_learning_rate", 1.0e-5))
MIN_CLIP_EPS = float(HPARAMS.get("min_clip_eps", 0.05))
DECAY_ENTROPY_COEF = bool(HPARAMS.get("decay_entropy_coef", True))
MIN_ENTROPY_COEF = float(HPARAMS.get("min_entropy_coef", 0.005))
TARGET_KL = float(HPARAMS.get("target_kl", 0.02))
VALUE_CLIP_EPS = float(HPARAMS.get("value_clip_eps", 0.2))
BASE_REWARD_SCALE = float(HPARAMS.get("base_reward_scale", 0.1))
PROGRESS_GAIN_SCALE = float(HPARAMS.get("progress_gain_scale", 3.0))
PROGRESS_LEVEL_SCALE = float(HPARAMS.get("progress_level_scale", 0.05))
NO_PROGRESS_PENALTY = float(HPARAMS.get("no_progress_penalty", 0.03))
INCOMPLETE_PENALTY = float(HPARAMS.get("incomplete_penalty", 6.0))
COMPLETION_BONUS = float(HPARAMS.get("completion_bonus", 20.0))
STEP_PENALTY = float(HPARAMS.get("step_penalty", 0.005))
REWARD_CLIP_ABS = float(HPARAMS.get("reward_clip_abs", 5.0))
CHECKPOINT_PATH = BASE_DIR / str(HPARAMS["checkpoint_path"])
LOG_PATH = BASE_DIR / str(HPARAMS["log_path"])
RESUME_FROM_CHECKPOINT = bool(HPARAMS.get("resume_from_checkpoint", False))


def configure_logging() -> None:
    logger.add(LOG_PATH, level="INFO")


def make_env(environment_name: str) -> gym.Env:
    env = gym.make(environment_name, reward_function=reward_function)
    env = FlattenObservation(env)
    env = RecordEpisodeStatistics(env)
    return env


def to_tensor(observation: np.ndarray, device: torch.device) -> torch.Tensor:
    obs = np.asarray(observation, dtype=np.float32)
    obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=0.0)
    return torch.as_tensor(obs, dtype=torch.float32, device=device)


def env_action(action: torch.Tensor, discrete: bool) -> Any:
    action_np = action.detach().cpu().numpy()
    return int(action_np.item()) if discrete else action_np


def shape_reward(
    raw_reward: float,
    progress: float,
    done: bool,
    terminated: bool,
    reward_state: dict[str, float],
) -> float:
    prev_progress = float(reward_state.get("prev_progress", 0.0))
    progress_delta = progress - prev_progress
    if progress_delta < -1.0:
        progress_delta = progress
    reverse_progress = max(0.0, -progress_delta)
    progress_delta = max(0.0, progress_delta)

    shaped = BASE_REWARD_SCALE * max(raw_reward, 0.0)
    shaped += PROGRESS_GAIN_SCALE * progress_delta
    shaped += PROGRESS_LEVEL_SCALE * (progress / 100.0)
    shaped -= STEP_PENALTY

    if progress_delta <= 1e-6:
        shaped -= NO_PROGRESS_PENALTY
    if reverse_progress > 0.0:
        shaped -= PROGRESS_GAIN_SCALE * reverse_progress

    if done and progress >= 100.0:
        shaped += COMPLETION_BONUS
    elif done:
        # Penalize all incomplete episodes (crash OR timeout), scaled by how little
        # of the lap was completed, to avoid local minima at low progress.
        shaped -= INCOMPLETE_PENALTY * max(0.1, 1.0 - progress / 100.0)

    reward_state["prev_progress"] = 0.0 if done else progress
    if REWARD_CLIP_ABS > 0.0:
        shaped = max(-REWARD_CLIP_ABS, min(REWARD_CLIP_ABS, shaped))
    return float(shaped)


def linear_decay(start: float, end: float, progress: float) -> float:
    progress = min(max(progress, 0.0), 1.0)
    return start + (end - start) * progress


def train() -> None:
    configure_logging()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}, total_steps: {TOTAL_STEPS}, batch_size: {BATCH_SIZE}, learning_rate: {LEARNING_RATE}")

    env = make_env(ENVIRONMENT)
    if CHECKPOINT_PATH.exists():
        logger.info(f"Loading checkpoint: {CHECKPOINT_PATH}")
        agent = RaceAgent.load(CHECKPOINT_PATH, environment=env, map_location=device).to(device)
    else:
        logger.info("No checkpoint found. Creating a new agent.")
        agent = RaceAgent(environment=env).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=LEARNING_RATE, eps=1e-5)

    obs, _ = env.reset(seed=SEED)
    episode = 0
    episode_progress: list[float] = []
    all_episode_mean_progress: list[float] = []
    batch_observations: list[torch.Tensor] = []
    batch_actions: list[torch.Tensor] = []
    batch_logprobs: list[torch.Tensor] = []
    batch_values: list[torch.Tensor] = []
    batch_rewards: list[float] = []
    batch_terminated: list[float] = []
    batch_progress: list[float] = []
    last_next_obs_t = to_tensor(obs, device)
    last_terminated = False
    reward_state: dict[str, float] = {"prev_progress": 0.0}

    def optimize_batch(current_step: int, bootstrap_obs: torch.Tensor, bootstrap_terminated: bool) -> None:
        if not batch_rewards:
            return
        train_progress = current_step / max(1.0, float(TOTAL_STEPS))
        if DECAY_LR_AND_CLIP:
            current_lr = linear_decay(LEARNING_RATE, MIN_LEARNING_RATE, train_progress)
            current_clip_eps = linear_decay(CLIP_EPS, MIN_CLIP_EPS, train_progress)
        else:
            current_lr = LEARNING_RATE
            current_clip_eps = CLIP_EPS

        if DECAY_ENTROPY_COEF:
            current_entropy_coef = linear_decay(ENTROPY_COEF, MIN_ENTROPY_COEF, train_progress)
        else:
            current_entropy_coef = ENTROPY_COEF

        for group in optimizer.param_groups:
            group["lr"] = current_lr

        obs_batch = torch.stack(batch_observations)
        if agent.is_discrete:
            action_batch = torch.stack(batch_actions).long().view(-1)
        else:
            action_batch = torch.stack(batch_actions).float()
        old_logprob_batch = torch.stack(batch_logprobs).float().view(-1)
        value_batch = torch.stack(batch_values).float().view(-1)
        reward_batch = torch.as_tensor(batch_rewards, device=device, dtype=torch.float32)
        terminated_batch = torch.as_tensor(batch_terminated, device=device, dtype=torch.float32)

        with torch.no_grad():
            if bootstrap_terminated:
                next_value = torch.zeros(1, device=device, dtype=torch.float32)
            else:
                _, next_value = agent.forward(bootstrap_obs.unsqueeze(0))
                next_value = next_value.view(-1)

            advantages = torch.zeros_like(reward_batch)
            lastgaelam = torch.zeros(1, device=device, dtype=torch.float32)
            for t in reversed(range(reward_batch.shape[0])):
                if t == reward_batch.shape[0] - 1:
                    next_non_terminal = 1.0 - float(bootstrap_terminated)
                    next_values = next_value
                else:
                    next_non_terminal = 1.0 - terminated_batch[t]
                    next_values = value_batch[t + 1]

                delta = reward_batch[t] + GAMMA * next_values * next_non_terminal - value_batch[t]
                lastgaelam = delta + GAMMA * GAE_LAMBDA * next_non_terminal * lastgaelam
                advantages[t] = lastgaelam

            returns = advantages + value_batch

        if NORMALIZE_ADVANTAGE:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        batch_size = reward_batch.shape[0]
        minibatch_size = min(MINIBATCH_SIZE, batch_size)
        batch_indices = np.arange(batch_size)

        policy_loss_acc = 0.0
        value_loss_acc = 0.0
        entropy_acc = 0.0
        approx_kl_acc = 0.0
        clipfrac_acc = 0.0
        updates = 0
        stop_early = False

        for _ in range(PPO_EPOCHS):
            np.random.shuffle(batch_indices)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_idx = batch_indices[start:end]
                mb_idx_t = torch.as_tensor(mb_idx, device=device, dtype=torch.long)

                mb_obs = obs_batch[mb_idx_t]
                mb_actions = action_batch[mb_idx_t]
                mb_old_logprob = old_logprob_batch[mb_idx_t]
                mb_old_values = value_batch[mb_idx_t]
                mb_advantages = advantages[mb_idx_t]
                mb_returns = returns[mb_idx_t]

                new_logprob, entropy, new_value = agent.evaluate_actions(mb_obs, mb_actions)
                new_value = new_value.view(-1)
                logratio = new_logprob - mb_old_logprob
                ratio = logratio.exp()

                unclipped = -mb_advantages * ratio
                clipped = -mb_advantages * torch.clamp(
                    ratio,
                    1.0 - current_clip_eps,
                    1.0 + current_clip_eps,
                )
                policy_loss = torch.max(unclipped, clipped).mean()
                value_loss_unclipped = (new_value - mb_returns).pow(2)
                value_pred_clipped = mb_old_values + torch.clamp(
                    new_value - mb_old_values,
                    -VALUE_CLIP_EPS,
                    VALUE_CLIP_EPS,
                )
                value_loss_clipped = (value_pred_clipped - mb_returns).pow(2)
                value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()
                entropy_loss = entropy.mean()

                batch_loss = policy_loss + VALUE_COEF * value_loss - current_entropy_coef * entropy_loss

                optimizer.zero_grad()
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD_NORM)
                optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    clipfrac = ((ratio - 1.0).abs() > current_clip_eps).float().mean()
                    if float(approx_kl.item()) > TARGET_KL:
                        stop_early = True

                policy_loss_acc += float(policy_loss.item())
                value_loss_acc += float(value_loss.item())
                entropy_acc += float(entropy_loss.item())
                approx_kl_acc += float(approx_kl.item())
                clipfrac_acc += float(clipfrac.item())
                updates += 1

                if stop_early:
                    break
            if stop_early:
                break

        mean_policy_loss = policy_loss_acc / max(1, updates)
        mean_value_loss = value_loss_acc / max(1, updates)
        mean_entropy = entropy_acc / max(1, updates)
        mean_approx_kl = approx_kl_acc / max(1, updates)
        mean_clipfrac = clipfrac_acc / max(1, updates)

        logger.info(
            f"step={current_step}, "
            f"policy_loss={mean_policy_loss:.6f}, "
            f"value_loss={mean_value_loss:.6f}, "
            f"entropy={mean_entropy:.6f}, "
            f"approx_kl={mean_approx_kl:.6f}, "
            f"clipfrac={mean_clipfrac:.4f}, "
            f"ppo_early_stop={stop_early}, "
            f"lr={current_lr:.7f}, "
            f"clip_eps={current_clip_eps:.4f}, "
            f"entropy_coef={current_entropy_coef:.6f}, "
            f"batch_mean_reward={float(np.mean(batch_rewards)):.4f}, "
            f"batch_mean_progress={float(np.mean(batch_progress)):.2f}"
        )

        batch_observations.clear()
        batch_actions.clear()
        batch_logprobs.clear()
        batch_values.clear()
        batch_rewards.clear()
        batch_terminated.clear()
        batch_progress.clear()

    for step in range(1, TOTAL_STEPS + 1):
        obs_t = to_tensor(obs, device)
        action, logprob, value = agent.sample_action(obs_t.unsqueeze(0))
        action = action.squeeze(0)
        logprob = logprob.squeeze(0)
        value = value.squeeze(0)

        next_obs, reward, terminated, truncated, info = env.step(env_action(action, agent.is_discrete))
        done = terminated or truncated
        next_obs_t = to_tensor(next_obs, device)
        last_next_obs_t = next_obs_t
        last_terminated = bool(terminated)

        batch_observations.append(obs_t.detach())
        batch_actions.append(action.detach())
        batch_logprobs.append(logprob.detach())
        batch_values.append(value.detach())
        progress = float(info.get("reward_params", {}).get("progress", 0.0))
        shaped_reward = shape_reward(float(reward), progress, done, bool(terminated), reward_state)
        batch_rewards.append(shaped_reward)
        batch_terminated.append(float(terminated))
        batch_progress.append(progress)
        if len(batch_rewards) == BATCH_SIZE:
            optimize_batch(step, next_obs_t.detach(), bool(terminated))

        episode_progress.append(progress)
        obs = next_obs

        if done:
            episode += 1
            mean_progress = float(np.mean(episode_progress)) if episode_progress else 0.0
            all_episode_mean_progress.append(mean_progress)
            #logger.info(
            #    f"episode={episode}, step={step}, "
            #    f"return={info['episode']['r']:.3f}, "
            #    f"length={info['episode']['l']}, "
            #    f"mean_progress={mean_progress:.2f}"
            #)
            obs, _ = env.reset()
            episode_progress.clear()

    overall_mean_progress = (
        float(np.mean(all_episode_mean_progress)) if all_episode_mean_progress else 0.0
    )
    logger.info(f"Training finished. overall_mean_progress={overall_mean_progress:.2f}")

    if batch_rewards:
        optimize_batch(TOTAL_STEPS, last_next_obs_t.detach(), last_terminated)

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    agent.save(CHECKPOINT_PATH)
    logger.info(f"Saved checkpoint: {CHECKPOINT_PATH}")
    env.close()


if __name__ == "__main__":
    train()
