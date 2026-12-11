import torch
from torch import nn
from torch import optim
import gymnasium as gym
import numpy as np

import typing as tt
from dataclasses import dataclass


@dataclass
class Config:
    lr = 0.01
    hidden_size = 64
    episodes_per_batch = 16
    reward_boundary_percentile = 70


@dataclass
class EpisodeStep:
    observation: np.ndarray
    action: int


@dataclass
class Episode:
    total_reward: float
    steps: tt.List[EpisodeStep]


class Policy(nn.Module):
    def __init__(self, n_obs: int, n_hidden: int, n_actions: int) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_obs, n_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(n_hidden, n_actions),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


def generate_batches(
    env: gym.Env, policy: Policy, episodes_per_batch: int
) -> tt.Generator[tt.List[Episode]]:
    batch: tt.List[Episode] = []
    episode_reward: float = 0.0
    episode_steps: tt.List[EpisodeStep] = []

    obs, _ = env.reset()
    assert isinstance(obs, np.ndarray)

    softmax = nn.Softmax(dim=1)

    while True:
        obs_t = torch.tensor(np.expand_dims(obs, 0), dtype=torch.float32)
        act_probs_t: torch.Tensor = softmax(policy(obs_t))
        act_probs = act_probs_t.detach().numpy()[0]
        action = np.random.choice(
            len(act_probs), p=act_probs
        )  # actions are discrete, so using len(act_probs) is fine

        next_obs, reward, is_done, is_trunc, _ = env.step(action)
        episode_reward += float(reward)
        episode_steps.append(
            EpisodeStep(observation=obs, action=action)
        )  # every episode step contains O_{t-1} observation and A_{t} action

        if is_done or is_trunc:
            batch.append(Episode(total_reward=episode_reward, steps=episode_steps))
            episode_reward = 0.0
            episode_steps = []

            next_obs, _ = env.reset()

            if len(batch) == episodes_per_batch:
                yield batch
                batch = []

        obs = next_obs


def filter_batch(
    batch: tt.List[Episode], percentile: float
) -> tt.Tuple[torch.FloatTensor, torch.LongTensor, float, float]:
    rewards = list(map(lambda s: s.total_reward, batch))
    reward_bound = float(np.percentile(rewards, percentile))
    reward_mean = float(np.mean(rewards))

    filtered_obs: tt.List[np.ndarray] = []
    filtered_acts: tt.List[int] = []

    for ep in batch:
        if ep.total_reward < reward_bound:
            continue

        filtered_obs.extend(map(lambda s: s.observation, ep.steps))
        filtered_acts.extend(map(lambda s: s.action, ep.steps))

    return (
        torch.FloatTensor(np.array(filtered_obs)),
        torch.LongTensor(filtered_acts),
        reward_bound,
        reward_mean,
    )


if __name__ == "__main__":
    config = Config()

    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = gym.wrappers.RecordVideo(
        env, video_folder="out/videos", episode_trigger=lambda t: t % 100 == 0
    )
    assert env.observation_space.shape is not None
    n_obs = env.observation_space.shape[0]
    assert isinstance(env.action_space, gym.spaces.Discrete)
    n_actions = int(env.action_space.n)

    policy = Policy(n_obs, config.hidden_size, n_actions)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(params=policy.parameters(), lr=config.lr)

    for i, batch in enumerate(generate_batches(env, policy, config.episodes_per_batch)):
        filtered_obs, filtered_acts, reward_bound, reward_mean = filter_batch(
            batch, config.reward_boundary_percentile
        )

        if reward_mean > 480:
            break

        optimizer.zero_grad()
        policy_acts = policy(filtered_obs)
        loss = loss_fn(policy_acts, filtered_acts)
        loss.backward()
        optimizer.step()

        print(f"[{i}] reward mean = {reward_mean}, loss = {loss}")

    env.close()
