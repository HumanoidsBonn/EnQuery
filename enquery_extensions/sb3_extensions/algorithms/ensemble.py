import numpy as np
import time
import torch as th
from torch.nn import functional as F
from stable_baselines3.td3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit, RolloutReturn, MaybeCallback
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar, Union
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.noise import ActionNoise
from copy import deepcopy
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy
from igibson_extensions.wrapper.env import BaseEnv
from igibson_extensions.wrapper.observation import MinPoolRays
from stable_baselines3.common.utils import polyak_update
import os

SelfTD3 = TypeVar("SelfTD3", bound="TD3Ensemble")

class TD3Ensemble:

    def __init__(self, num_policies, train_envs, policy_kwargs, action_penalty_weight=0.05, raw_model="./models/baseline/baseline_model_5.zip", buffer_path="./models/baseline/baseline_model_buffer_5.pkl"):
        self.num_timesteps = 0
        self.learning_starts = 1000
        self.models = []
        self.callbacks = []
        self.envs = train_envs
        self.action_penalty_weight = action_penalty_weight
        for t in range(num_policies):
            n_actions = train_envs[t].action_space.shape[-1]
            action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))

            #model = TD3("MultiInputPolicy", train_envs[t], verbose=1, action_noise=action_noise, learning_rate=0.0001, learning_starts=1000, policy_kwargs=policy_kwargs)
            model = TD3.load(raw_model)
            model.set_env(train_envs[t])
            #model.actor.load_state_dict(loaded_model.actor.state_dict())
            #model.critic.load_state_dict(loaded_model.critic.state_dict())
            model.load_replay_buffer(buffer_path)
            model.env.reset()
            self.models.append(model)

    def train_model(self, model: TD3, gradient_steps: int, batch_size: int = 100) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        model.policy.set_training_mode(True)

        # Update learning rate according to lr schedule
        model._update_learning_rate([model.actor.optimizer, model.critic.optimizer])

        actor_losses, critic_losses = [], []
        for _ in range(gradient_steps):
            model._n_updates += 1
            # Sample replay buffer
            replay_data = model.replay_buffer.sample(batch_size, env=model._vec_normalize_env)

            with th.no_grad():
                # Select action according to policy and add clipped noise
                noise = replay_data.actions.clone().data.normal_(0, model.target_policy_noise)
                noise = noise.clamp(-model.target_noise_clip, model.target_noise_clip)
                next_actions = (model.actor_target(replay_data.next_observations) + noise).clamp(-1, 1)

                # Compute the next Q-values: min over all critics targets
                next_q_values = th.cat(model.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * model.gamma * next_q_values

            # Get current Q-values estimates for each critic network
            current_q_values = model.critic(replay_data.observations, replay_data.actions)

            # Compute critic loss
            critic_loss = sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            critic_losses.append(critic_loss.item())

            # Optimize the critics
            model.critic.optimizer.zero_grad()
            critic_loss.backward()
            model.critic.optimizer.step()

            observations = replay_data.observations["task_obs"]
            distances = observations[:,0]
            distances = th.where(distances < 2, th.tensor(2), distances)
            distances = th.where(distances > 10, th.tensor(10), distances)
            # scale penalty linearly based on distance to target
            # max_penalty with distance > 10
            # penalty 0 with disance < 1

            action_penalty = th.tensor(0.)
            action_penalty_values = []
            actions = model.actor(replay_data.observations)
            for other_models in self.models:
                if model == other_models:
                    continue
                with th.no_grad():
                    other_actions = other_models.actor(replay_data.observations)
                action_value_difference = th.pow(th.subtract(actions,other_actions), 2).sum()
                action_value_difference = action_value_difference / (0.5**2 + 6.28**2)
                action_value_difference = action_value_difference * (1/8*distances-1/4)
                action_penalty_values.append(action_value_difference)
            action_penalty = th.mean(th.stack(action_penalty_values))

            # Delayed policy updates
            if model._n_updates % model.policy_delay == 0:
                # Compute actor loss
                actor_loss = -model.critic.q1_forward(replay_data.observations, model.actor(replay_data.observations)).mean() - action_penalty * self.action_penalty_weight
                actor_losses.append(actor_loss.item())

                # Optimize the actor
                model.actor.optimizer.zero_grad()
                actor_loss.backward()
                model.actor.optimizer.step()

                polyak_update(model.critic.parameters(), model.critic_target.parameters(), model.tau)
                polyak_update(model.actor.parameters(), model.actor_target.parameters(), model.tau)
                # Copy running stats, see GH issue #996
                polyak_update(model.critic_batch_norm_stats, model.critic_batch_norm_stats_target, 1.0)
                polyak_update(model.actor_batch_norm_stats, model.actor_batch_norm_stats_target, 1.0)
        #model.logger.record("train/weight_penalty_modifier", self.weight_penalty_modifier)
        #model.logger.record("train/n_updates", model._n_updates, exclude="tensorboard")
        #if len(actor_losses) > 0:
         #   model.logger.record("train/actor_loss", np.mean(actor_losses))
        #model.logger.record("train/critic_loss", np.mean(critic_losses))

    def save(self, path):
        for model_idx, model in enumerate(self.models):
            model.save(os.path.join(path, f"model_{model_idx}"))

    def learn(
        self: SelfTD3,
        total_timesteps: int,
        log_interval: int = 9999999999,
        tb_log_name: str = "TD3",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False
    ) -> SelfTD3:

        for model_idx, model in enumerate(self.models):
            checkpoint_callback = CheckpointCallback(save_freq=10000, save_path='./checkpoints/', name_prefix=f"{model_idx}")
            callbacks = [checkpoint_callback]
            total_timesteps, model_callback = model._setup_learn(
                total_timesteps,
                callbacks,
                reset_num_timesteps,
                tb_log_name,
                progress_bar,
            )
            self.callbacks.append(model_callback)
        iterations = 0
        while self.num_timesteps < total_timesteps:
            iterations += 1
            for model_idx, model in enumerate(self.models):
        
                rollout = model.collect_rollouts(
                    model.env,
                    train_freq=model.train_freq,
                    action_noise=model.action_noise,
                    callback = self.callbacks[model_idx],
                    learning_starts=self.learning_starts,
                    replay_buffer=model.replay_buffer,
                    log_interval=log_interval,
                )

                if rollout.continue_training is False:
                    break

                if self.num_timesteps > 0 and self.num_timesteps > self.learning_starts:
                    # If no `gradient_steps` is specified,
                    # do as many gradients steps as steps performed during the rollout
                    gradient_steps = model.gradient_steps if model.gradient_steps >= 0 else rollout.episode_timesteps
                    # Special case when the user passes `gradient_steps=0`
                    if gradient_steps > 0:
                        self.train_model(model=model, batch_size=model.batch_size, gradient_steps=gradient_steps)
            self.num_timesteps = max([model.num_timesteps for model in self.models])

        return self
