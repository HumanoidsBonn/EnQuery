import logging
import torch
import torch.nn as nn
import random
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from stable_baselines3 import TD3
import numpy as np
import os


############## Helper functions ##############

def train(reward_model, train_dataloader, test_dataloader, epochs=3, save_path="", best_accuracy=0):
    optimizer = torch.optim.Adam(reward_model.parameters(), lr=0.0001,betas=(0.9,0.95))
    train_losses = []
    test_accuracy = []
    for epoch in range(epochs):
        epoch_losses = []
        epoch_test_accuracies = []
        for observations, actions, labels in train_dataloader:
            optimizer.zero_grad()
            output_0 = reward_model(observations[0], actions[0])
            output_1 = reward_model(observations[1], actions[1])
            labels = labels.reshape(labels.shape[0],1)
            preds = (output_1 >= output_0).float()
            accuracy = (preds==labels).sum()/preds.shape[0]
            # We are adding 1e-10 within the log, because if output_1 == output_0 the logarithm is -inf
            loss = -(labels * torch.log(torch.sigmoid(output_1-output_0)+torch.ones(output_0.shape)*1e-10) + (torch.ones(size=output_0.shape)-labels) * torch.log(torch.ones(size=output_0.shape)-torch.sigmoid(output_1-output_0)+torch.ones(output_0.shape)*1e-10)) #+ 0.005 * torch.mean(output_1)**2 + 0.005 * torch.mean(output_0)**2
            loss = loss.mean()
            epoch_losses.append(loss.detach().numpy())
            loss.backward()
            optimizer.step()
        for observations, actions, labels in test_dataloader:
            output_0 = reward_model(observations[0], actions[0])
            output_1 = reward_model(observations[1], actions[1])
            preds = (output_1 >= output_0).float()
            labels = labels.reshape(labels.shape[0],1).float()
            accuracy = (preds==labels).sum()/preds.shape[0]
            epoch_test_accuracies.append(accuracy)
        #print(f"Epoch {epoch+1} loss: {np.array(epoch_losses).mean()}")
        if np.array(epoch_test_accuracies).mean() > best_accuracy:
            if save_path is not None and save_path != "":
                model_directory = os.path.dirname(save_path)
                if(not os.path.exists(model_directory)):
                    os.makedirs(model_directory, exist_ok=True)
                torch.save(reward_model.state_dict(), save_path)
            best_accuracy = np.array(epoch_test_accuracies).mean()
        logging.info(f"Epoch {epoch+1} test accuracy: {np.array(epoch_test_accuracies).mean()}")
    return best_accuracy

def train_test_split_shuffle(buffer_trajectories, test_split=0.5, seed=0):
    index_list = list(range(len(buffer_trajectories)))
    random.seed(seed)
    random.shuffle(index_list)
    test_trajectories = []
    train_trajectories = []
    for index in index_list[:int(test_split*len(index_list))]:
        test_trajectories.append(buffer_trajectories[index])
    for index in index_list[int(test_split*len(index_list)):]:
        train_trajectories.append(buffer_trajectories[index])
    return train_trajectories, test_trajectories

def order_tuples(tuple, order):
    new_tuple = (tuple[order[0]], tuple[order[1]])
    return new_tuple

def get_box_positions(eval_env, target):
    cubes = []
    target_dist_min = 1.5
    target_dist_max = 7
    for x in range(len(eval_env.task.cubes)):
        max_trials = 100
        for _ in range(max_trials):
            _, initial_pos = eval_env.scene.get_random_point(floor=eval_env.task.floor_num)
            initial_pos[2] = 0
            dist = np.linalg.norm(initial_pos)
            if target_dist_min < dist * 2 < target_dist_max and np.linalg.norm(initial_pos-target) > 3:
                cubes.append(initial_pos)
                break
    return cubes

def reset_env(eval_env, start, target, start_orientation, cubes):
    _ = eval_env.reset()
    eval_env.task.target_pos = target
    eval_env.robots[0].set_position(start)
    eval_env.robots[0].set_orientation(start_orientation)
    for idx, cube in enumerate(eval_env.task.cubes):
        cube.set_position(cubes[idx])
    _ = eval_env.observation(eval_env.get_state())
    observation, reward, done, info = eval_env.step([0,0])
    observation, reward, done, info = eval_env.step([0,0])
    return observation, None

def oracle_min_distance_pedestrian(path1, path2):
    # The human is at (0,0), so we can just take the min distance to the origin
    min_distance_1 = np.inf
    for timestep in path1:
        if np.linalg.norm(timestep["robot_position"]) < min_distance_1:
            min_distance_1 = np.linalg.norm(timestep["robot_position"])
    min_distance_2 = np.inf
    for timestep in path2:
        if np.linalg.norm(timestep["robot_position"]) < min_distance_2:
            min_distance_2 = np.linalg.norm(timestep["robot_position"])
    
    if min_distance_1 > min_distance_2:
        return (1,0)
    else:
        return (0,1)

############# Dataset Classes ##############

class SegmentPairDataset(Dataset):
    def __init__(self, trajectories, segment_length=20, num_segments=20, sampling_strategy="uniform", seed=0, ensemble_reward_model=None):

        self.segments = []
        self.labels = []
        self.observations = []
        self.actions = []
        self.segment_length = segment_length
        self.sampled_pairs = 0

        for start_configuration in range(len(trajectories)):
            trajectory = trajectories[start_configuration]["agent_trajectories"][0]
            num_trajectory_segments = len(trajectory) // segment_length
            for segment_idx in range(num_trajectory_segments):
                segment = trajectory[segment_idx*segment_length:(segment_idx+1)*segment_length]
                self.segments.append(segment)
        
        segment_pairs = self.sample_new_segment_pairs(num_segments, sampling_strategy, segment_length, ensemble_reward_model, seed=seed)
        
        self.add_segment_pairs(segment_pairs)

    def sample_new_segment_pairs(self, num_segments, sampling_strategy, segment_length, ensemble_reward_model=None, seed=0):
        segment_pairs = []
        segment_pair_candidates = []
        for segment_1 in range(len(self.segments)):
            for segment_2 in range(segment_1, len(self.segments)):
                if segment_1 != segment_2:
                    segment_pair_candidates.append((segment_1, segment_2))
                    

        random.seed(seed)
        if sampling_strategy == "uniform":
            for _ in range(num_segments):
                segment_pair = segment_pair_candidates[np.random.randint(0,len(segment_pair_candidates))]
                segment_pairs.append(segment_pair)
        elif sampling_strategy == "variance":
            assert(ensemble_reward_model is not None)
            variances = []
            for segment in self.segments:
                variances.append(ensemble_reward_model.variance(segment).item())
            num_required_indices = int(np.ceil((1+np.sqrt(1+8*num_segments))/2))
            sampled_indices = np.argsort(variances)[-num_required_indices:].tolist()
            for index in range(len(sampled_indices)):
                for other_index in range(index, len(sampled_indices)):
                    if index != other_index:
                        segment_pairs.append((sampled_indices[index],sampled_indices[index]))
            segment_pairs = segment_pairs[:num_segments]
        elif sampling_strategy == "all":
            segment_pairs = segment_pair_candidates
        self.sampled_pairs += len(segment_pairs)
        return segment_pairs
    
    def add_segment_pairs(self, segment_pairs):
        for pair in segment_pairs:
            order = [0,1]        
            ranking = oracle_min_distance_pedestrian(self.segments[pair[0]], self.segments[pair[1]])
            random.shuffle(order)
            ranking = order_tuples(ranking, order)
            for step in range(self.segment_length):
                observations = (
                    self.segments[pair[0]][step]["observation"],
                    self.segments[pair[1]][step]["observation"]
                )
                
                actions = (
                    self.segments[pair[0]][step]["action"],
                    self.segments[pair[1]][step]["action"]
                )

                # Required due to imbalance
                observations = order_tuples(observations, order)
                actions = order_tuples(actions, order)

                self.observations.append(observations)
                self.labels.append(np.argmax(ranking))
                self.actions.append(actions)

        for obs_idx, obs in enumerate(self.observations):
            self.observations[obs_idx][0]["scan"] = self.observations[obs_idx][0]["scan"].astype(np.float32)
            self.observations[obs_idx][0]["task_obs"] = self.observations[obs_idx][0]["task_obs"].astype(np.float32)
            self.observations[obs_idx][1]["scan"] = self.observations[obs_idx][1]["scan"].astype(np.float32)
            self.observations[obs_idx][1]["task_obs"] = self.observations[obs_idx][1]["task_obs"].astype(np.float32)
            
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self,index):
        return self.observations[index], self.actions[index], self.labels[index]

class EnsemblePairDataset(Dataset):
    
    def __init__(self, trajectories, num_trajectories=20, sampling_strategy="uniform", seed=0):

        self.trajectories = []
        self.trajectory_pairs = []
        trajectory_pair_candidates = []
        
        for start_configuration in range(len(trajectories)):
            ensemble = trajectories[start_configuration]["agent_trajectories"]
            indices = []
            for trajectory in ensemble:
                self.trajectories.append(trajectory)
                indices.append(len(self.trajectories)-1)

            for trajectory_idx in range(len(indices)):
                for other_trajectory_idx in range(trajectory_idx, len(indices)):
                    if trajectory_idx != other_trajectory_idx:
                        trajectory_pair_candidates.append((indices[trajectory_idx], indices[other_trajectory_idx]))
        
        self.labels = []
        self.observations = []
        self.actions = []
        random.seed(seed)
        if sampling_strategy == "uniform":
            for _ in range(num_trajectories):
                trajectory_pair = trajectory_pair_candidates[np.random.randint(0,len(trajectory_pair_candidates))]
                self.trajectory_pairs.append(trajectory_pair)
        elif sampling_strategy == "all":
            self.trajectory_pairs = trajectory_pair_candidates
        
        for pair in self.trajectory_pairs:

            order = [0,1]        
            ranking = oracle_min_distance_pedestrian(self.trajectories[pair[0]], self.trajectories[pair[1]])
            random.shuffle(order)
            ranking = order_tuples(ranking, order)
            trajectory_0_len = len(self.trajectories[pair[0]])
            trajectory_1_len = len(self.trajectories[pair[1]])
            for step in range(min(trajectory_0_len, trajectory_1_len)):
                step_0 = step if trajectory_0_len < trajectory_1_len else round(step * trajectory_0_len/trajectory_1_len)
                step_1 = step if trajectory_0_len >= trajectory_1_len else round(step * trajectory_1_len/trajectory_0_len)
                observations = (
                    self.trajectories[pair[0]][step_0]["observation"],
                    self.trajectories[pair[1]][step_1]["observation"]
                )
                
                actions = (
                    self.trajectories[pair[0]][step_0]["action"],
                    self.trajectories[pair[1]][step_1]["action"]
                )

                # Required due to imbalance
                observations = order_tuples(observations, order)
                actions = order_tuples(actions, order)

                self.observations.append(observations)
                self.labels.append(np.argmax(ranking))
                self.actions.append(actions)

        for obs_idx, obs in enumerate(self.observations):
            self.observations[obs_idx][0]["scan"] = self.observations[obs_idx][0]["scan"].astype(np.float32)
            self.observations[obs_idx][0]["task_obs"] = self.observations[obs_idx][0]["task_obs"].astype(np.float32)
            self.observations[obs_idx][1]["scan"] = self.observations[obs_idx][1]["scan"].astype(np.float32)
            self.observations[obs_idx][1]["task_obs"] = self.observations[obs_idx][1]["task_obs"].astype(np.float32)

        assert(len(self.labels) == len(self.observations) == len(self.actions))

    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self,index):
        return self.observations[index], self.actions[index], self.labels[index]
    
############## Reward Model Classes ##############

class RewardModel(nn.Module):
    def __init__(self, agent_model):
        super(RewardModel, self).__init__()
        model = TD3.load(agent_model)
        self.feature_extractor = model.critic.features_extractor
        self.critic_network = model.critic.qf0

    def train_model(self, save_path, buffer, queries=15, test_split=0.25, dataset_type=EnsemblePairDataset):
        train_trajectories, test_trajectories = train_test_split_shuffle(buffer.trajectories, test_split=test_split)
        pair_test_dataset = dataset_type(test_trajectories, sampling_strategy="all")
        max_accuracy = 0
        for run in range(5):
            logging.info(f"Training run {run+1}/5")
            if dataset_type is EnsemblePairDataset:
                kwargs = {
                    "num_trajectories": queries
                }
            else:
                kwargs = {
                    "num_segments": queries
                }
            pair_train_dataset = dataset_type(train_trajectories, **kwargs)
            train_dataloader = DataLoader(pair_train_dataset, batch_size=16, shuffle=True, num_workers=0)
            test_dataloader = DataLoader(pair_test_dataset, batch_size=16, shuffle=True, num_workers=0)
            _ = self.train()
            max_accuracy = train(self, train_dataloader, test_dataloader, 20, save_path, best_accuracy=max_accuracy)

        logging.info(f"Training finished with accuracy: {max_accuracy}")

    def forward(self, obs, actions):
        x = self.feature_extractor(obs)
        x = torch.cat([x, actions], dim=1)
        x = self.critic_network(x)
        return x

