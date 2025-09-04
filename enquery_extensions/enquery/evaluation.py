import os
import pickle
import numpy as np
from stable_baselines3 import TD3
import pandas as pd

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

def oracle_min_distance_pedestrian(path):
    # The human is at (0,0), so we can just take the min distance to the origin
    min_distance_1 = np.inf
    for timestep in path:
        if np.linalg.norm(timestep) < min_distance_1:
            min_distance_1 = np.linalg.norm(timestep)
    return min_distance_1

def evaluate_agents(eval_env, agents_path, env_configurations, raw_model_path, replay_buffer_path, evaluation_path):

    baseline_stat_path = f"{evaluation_path}/raw_model_stats.pkl"
    agent_stat_path = f"{evaluation_path}/agent_stats.pkl"
    result_csv = f"{evaluation_path}/results.csv"
    with open(env_configurations, "rb") as f:
        saved_configuration = pickle.load(f)

    if not os.path.exists(baseline_stat_path):

        baseline = TD3.load(raw_model_path)
        baseline.load_replay_buffer(replay_buffer_path)
        oracle_metrics = []
        collisions = 0
        failed_runs_timeout = 0
        failed_runs_collision = 0
        runs = 0
        for configuration in saved_configuration:
            observation, state = reset_env(eval_env, **configuration)
            path = []
            steps = 0
            runs += 1
            while True:
                action, state = baseline.predict(observation, state=state)
                new_observation, reward, done, info = eval_env.step(action)
                x, y, _ = eval_env.get_robot_pose_and_yaw()
                path.append([x,y])
                trans_vel, rot_vel = action
                if len(eval_env.collision_links) > 0:
                    collisions += 1
                observation = new_observation
                
                if done and len(eval_env.collision_links) > 0 and steps <490:
                    failed_runs_collision += 1
                elif done and steps > 490:
                    failed_runs_timeout += 1
                if done:
                    break
                steps += 1
            oracle_metrics.append(oracle_min_distance_pedestrian(path))
        baseline_stats = {
            "collisions": collisions,
            "failed_runs_timeout": failed_runs_timeout,
            "failed_runs_collision": failed_runs_collision,
            "success_rate": (failed_runs_timeout+failed_runs_collision)/runs,
            "min_distances": oracle_metrics
        }
        with open(baseline_stat_path, "wb") as f:
            pickle.dump(baseline_stats, f)
    else:
        with open(baseline_stat_path, "rb") as f:
            baseline_stats = pickle.load(f)

    stats = {}
    for model_name in os.listdir(agents_path):
        print(model_name)
        collisions = 0
        failed_runs_timeout = 0
        failed_runs_collision = 0
        runs = 0
        model = TD3.load(f"{agents_path}/{model_name}")
        oracle_metrics = []
        for configuration in saved_configuration:
            observation, state = reset_env(eval_env, **configuration)
            runs += 1
            steps = 0
            path = []
            while True:
                action, state = model.predict(observation, state=state)
                new_observation, reward, done, info = eval_env.step(action)
                x, y, _ = eval_env.get_robot_pose_and_yaw()
                path.append([x,y])
                trans_vel, rot_vel = action
                if len(eval_env.collision_links) > 0:
                    collisions += 1
                observation = new_observation
                
                if done and len(eval_env.collision_links) > 0 and steps <490:
                    failed_runs_collision += 1
                elif done and steps > 490:
                    failed_runs_timeout += 1
                if done:
                    break
                steps += 1
            oracle_metrics.append(oracle_min_distance_pedestrian(path))

        stats[model_name] = {
            "collisions": collisions,
            "failed_runs_timeout": failed_runs_timeout,
            "failed_runs_collision": failed_runs_collision,
            "success_rate": 1.0-(failed_runs_collision+failed_runs_timeout)/runs,
            "min_distances": oracle_metrics,
            "difference_to_baseline": (np.array(oracle_metrics) - np.array(baseline_stats["min_distances"])).tolist(),
            "mean_distance": np.mean(oracle_metrics),
            "std_baseline": np.std((np.array(oracle_metrics) - np.array(baseline_stats["min_distances"])))
        }
    with open(agent_stat_path, "wb") as f:
        pickle.dump(stats, f)
    for key in stats:
        stats[key]["mean_baseline_diff"] = (np.array(stats[key]["min_distances"])-np.array(baseline_stats["min_distances"])).mean()

    
        ds = pd.DataFrame.from_dict(stats)
        ds.transpose().to_csv(result_csv)