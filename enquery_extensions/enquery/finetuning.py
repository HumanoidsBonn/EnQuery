import torch
from stable_baselines3 import TD3
import numpy as np
from stable_baselines3.common.utils import polyak_update
from .reward_model import RewardModel

def get_reward(reward_model, buffer, data_index):
    with torch.no_grad():
        reward = reward_model({"scan": torch.tensor(buffer.observations["scan"][data_index]), "task_obs": torch.tensor(buffer.observations["task_obs"][data_index])}, torch.tensor(buffer.actions[data_index]))
        return reward[0].detach().numpy()

def load_raw_model(raw_model_path, replay_buffer_path):
    model = TD3.load(raw_model_path)
    model.load_replay_buffer(replay_buffer_path)
    return model

def finetune_model(raw_model_path, replay_buffer_path, reward_model_path, weighting_factor_list, epochs=10, timesteps_per_epoch=10000, replay_buffer_size=None, save_folder=None):
    assert(save_folder is not None)

    reward_model = RewardModel(raw_model_path)
    reward_model.load_state_dict(torch.load(reward_model_path))
    reward_model = reward_model.eval()

    model = load_raw_model(raw_model_path, replay_buffer_path)
    current_buffersize = model.replay_buffer.pos
    
    if replay_buffer_size is not None:
        current_pos = 0
        for replay_buffer_copy_idx in range(replay_buffer_size):
            model.replay_buffer.observations["task_obs"][current_pos] = model.replay_buffer.observations["task_obs"][current_buffersize-replay_buffer_size+replay_buffer_copy_idx]
            model.replay_buffer.observations["scan"][current_pos] = model.replay_buffer.observations["scan"][current_buffersize-replay_buffer_size+replay_buffer_copy_idx]
            model.replay_buffer.actions[current_pos] = model.replay_buffer.actions[current_buffersize-replay_buffer_size+replay_buffer_copy_idx]
            model.replay_buffer.rewards[current_pos] = model.replay_buffer.rewards[current_buffersize-replay_buffer_size+replay_buffer_copy_idx]
            model.replay_buffer.dones[current_pos] = model.replay_buffer.dones[current_buffersize-replay_buffer_size+replay_buffer_copy_idx]
            model.replay_buffer.next_observations["task_obs"][current_pos] = model.replay_buffer.next_observations["task_obs"][current_buffersize-replay_buffer_size+replay_buffer_copy_idx]
            model.replay_buffer.next_observations["scan"][current_pos] = model.replay_buffer.next_observations["scan"][current_buffersize-replay_buffer_size+replay_buffer_copy_idx]
            current_pos +=1 
        while(current_pos < len(model.replay_buffer.actions)):
            model.replay_buffer.observations["task_obs"][current_pos] = model.replay_buffer.observations["task_obs"][-1]
            model.replay_buffer.observations["scan"][current_pos] = model.replay_buffer.observations["scan"][-1]
            model.replay_buffer.actions[current_pos] = model.replay_buffer.actions[-1]
            model.replay_buffer.rewards[current_pos] = model.replay_buffer.rewards[-1]
            model.replay_buffer.dones[current_pos] = model.replay_buffer.dones[-1]
            model.replay_buffer.next_observations["task_obs"][current_pos] = model.replay_buffer.next_observations["task_obs"][-1]
            model.replay_buffer.next_observations["scan"][current_pos] = model.replay_buffer.next_observations["scan"][-1]
            current_pos +=1
        model.replay_buffer.pos = replay_buffer_size
        current_buffersize = model.replay_buffer.pos
    original_rewards = np.array([reward[0] for reward in model.replay_buffer.rewards[:current_buffersize]])
    mean_reward = np.mean(original_rewards)
    std_reward = np.std(original_rewards)
    original_rewards = (original_rewards-mean_reward)/std_reward
    model_rewards = []
    for idx in range(current_buffersize):
        personalized_reward = get_reward(reward_model, model.replay_buffer, idx)
        model_rewards.append(personalized_reward)
        
    mean_reward_model = np.mean(model_rewards)
    std_reward_model = np.std(model_rewards)

    if type(weighting_factor_list) != list:
        weighting_factor_list = [weighting_factor_list]

    saved_replay_buffer = model.replay_buffer
    for weighting_factor in weighting_factor_list:
        model = load_raw_model(raw_model_path, replay_buffer_path)
        model.replay_buffer = saved_replay_buffer
        for idx in range(model.replay_buffer.pos):
            personalized_reward = get_reward(reward_model, model.replay_buffer, idx)
            personalized_reward = (personalized_reward - mean_reward_model)/std_reward_model
            new_reward = weighting_factor * personalized_reward + (1-weighting_factor) * original_rewards[idx]
            model.replay_buffer.rewards[idx] = np.array(new_reward)
        for epoch in range(epochs):
            actor_losses, critic_losses = [], []
            model.policy.set_training_mode(True)
            for step in range(timesteps_per_epoch):
                model._n_updates += 1
                replay_data = model.replay_buffer.sample(batch_size=model.batch_size, env=model._vec_normalize_env)
                with torch.no_grad():
                    # Select action according to policy and add clipped noise
                    noise = replay_data.actions.clone().data.normal_(0, model.target_policy_noise)
                    noise = noise.clamp(-model.target_noise_clip, model.target_noise_clip)
                    next_actions = (model.actor_target(replay_data.next_observations) + noise).clamp(-1, 1)

                    # Compute the next Q-values: min over all critics targets
                    next_q_values = torch.cat(model.critic_target(replay_data.next_observations, next_actions), dim=1)
                    next_q_values, _ = torch.min(next_q_values, dim=1, keepdim=True)
                    target_q_values = replay_data.rewards + (1 - replay_data.dones) * model.gamma * next_q_values

                # Get current Q-values estimates for each critic network
                current_q_values = model.critic(replay_data.observations, replay_data.actions)

                # Compute critic loss
                critic_loss = sum(torch.nn.functional.mse_loss(current_q, target_q_values) for current_q in current_q_values)
                critic_losses.append(critic_loss.item())

                # Optimize the critics
                model.critic.optimizer.zero_grad()
                critic_loss.backward()
                model.critic.optimizer.step()

                # Delayed policy updates
                if model._n_updates % model.policy_delay == 0:
                    # Compute actor loss
                    actor_loss = -model.critic.q1_forward(replay_data.observations, model.actor(replay_data.observations)).mean()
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
            model.save(f"{save_folder}/model_{weighting_factor}_{epoch}")