import click
import pybullet as p
from igibson.object_states.utils import detect_closeness
import numpy as np
import math
from igibson_extensions.wrapper.env import BaseEnv
from igibson_extensions.wrapper.observation import MinPoolRays
import os
from stable_baselines3 import TD3
from scipy.spatial.transform import Rotation as R
import pickle
import sys
import json

# This hack is required to be able to load modules trained on the old codebase
from sb3_extensions.buffers.save import *  
sys.modules['sb3_extensions.buffer'] = sys.modules['sb3_extensions.buffers.save']

def calculate_direction_vector(robot_pos, target_pos):
    return np.array(target_pos) - np.array(robot_pos)

def calculate_rotation_quaternion(robot_pos, target_pos, up_vector=(0, 1, 0)):
    direction = calculate_direction_vector(robot_pos, target_pos)
    direction = direction / np.linalg.norm(direction)  # Normalize the direction vector

    forward_vector = np.array([1, 0, 0])  # Assuming the robot's forward direction is along the Z-axis
    dot_product = np.dot(forward_vector, direction)

    if dot_product > 0.99999:  # The vectors are almost aligned
        return (0, 0, 0, 1)  # No rotation needed

    if dot_product < -0.99999:  # The vectors are opposite
        return (np.cross(np.array(up_vector), forward_vector), 0)  # 180 degree rotation

    rotation_axis = np.cross(forward_vector, direction)
    rotation_angle = math.acos(dot_product)

    q = quaternion_from_axis_angle(rotation_axis, rotation_angle)
    return q

def quaternion_from_axis_angle(axis, angle):
    axis = axis / np.linalg.norm(axis)  # Normalize the axis
    half_angle = angle / 2
    sin_half_angle = math.sin(half_angle)

    x = axis[0] * sin_half_angle
    y = axis[1] * sin_half_angle
    z = axis[2] * sin_half_angle
    w = math.cos(half_angle)

    return (x, y, z, w)


def setup_environment(env, robot_pos, config=None):
    _ = env.reset()
    if config is None:
        config = {
            "target_pos": [1.5,-1.5,0],
            "robot_pos": [-2.5,5,0],
            "cubes": [
                [-2,1,0.01],
                [0,-3,0.01],
                [1.5,3,0.01],
                [3.5,-3,0.01]
            ]
        }
    env.task.target_pos = config["target_pos"]
    for idx, cube in enumerate(env.task.cubes):
        p.resetBasePositionAndOrientation(cube.get_body_ids()[0], config["cubes"][idx], cube.get_orientation())
        #cube.set_position(config["cubes"][idx])
    robot_pos[2] = 0.51
    #state_id = p.saveState()
    #collisioFree = env.test_valid_position(env.robots[0], robot_pos, ignore_self_collision=True)
    #restoreState(state_id)
    env.robots[0].set_position(robot_pos)
    quaternion = calculate_rotation_quaternion(robot_pos, config["target_pos"])
    env.robots[0].set_orientation(quaternion)
    collision = detect_closeness(env.robots[0].get_body_ids()[0])
    if collision: 
        print("Collision!")
        return False
    else:
        robot_pos[2] = 0.1
        env.robots[0].set_position(robot_pos)
        quaternion = calculate_rotation_quaternion(robot_pos, config["target_pos"])
        env.robots[0].set_orientation(quaternion)
        return True
    
def pos_to_array(pos, width, min_x, min_y, max_x):
    assert min_x % width == 0
    assert min_y % width == 0
    x = pos[0] // width + (-1)*min_x / width
    y = pos[1] // width + (-1)*min_y / width

    x_values_per_row = (max_x - min_x) / width 
    return int(x * x_values_per_row + y)

def array_to_pos(index, width, min_x, min_y, max_y):
    x = index // ((max_y-min_y)/width)
    y = index % ((max_y-min_y)/width)
    x_pos = min_x + x * width + width / 2
    y_pos = min_y + y * width + width / 2
    return [x_pos, y_pos, 0]

def generate_streamplot_data(config, model_path, min_coordinate, max_coordinate, grid_width, streamlines_data_path, heatmap_data_path, stream_plot_config_path):
    stream_plot_config = None
    if stream_plot_config_path is not None:
        with open(stream_plot_config_path, "rb") as f:
            stream_plot_config = json.loads(f.read())

    eval_env = BaseEnv(
        config_file=config,
        mode="headless",
        action_timestep=1 / 5.0,
        physics_timestep=1 / 120.0,
    )
    eval_env = MinPoolRays(eval_env)

    array_size = int((max_coordinate - min_coordinate)/grid_width)**2
    print(array_size)
    # These vectors are used to store results
    vectors = {}

    if os.path.isfile(model_path):
        
        file_name = os.path.basename(model_path)
        model_files = [file_name]
        model_path = os.path.dirname(model_path)
        
    else:
        model_files = os.listdir(model_path)

    for agent in model_files:
        vectors[agent] = [[0,0,0] for _ in range(array_size)]

    visited_vectors = [False] * array_size
    visit_count = [0] * array_size

    for agent in model_files:
        visit_count = [0] * array_size
        model = TD3.load(os.path.join(model_path, agent))

        # iterate all grid positions as starting positions for agent
        for vector_index in range(array_size):
            print(f"{agent.replace('.zip','')}: {vector_index}/{array_size}")
            visited_vectors = [False] * array_size
            start_pos = array_to_pos(vector_index, grid_width, min_coordinate, min_coordinate, max_coordinate)

            if not setup_environment(eval_env, start_pos, config=stream_plot_config):
                continue

            observation = eval_env.observation(eval_env.get_state())
            state = None
            num_steps = 0
            direction = 0
            directions = []
            direction_set = False
            setting_direction = False
            while True:
                
                action, state = model.predict(observation, state=state)

                # Wait for 5 timesteps (due to initialization)
                if num_steps < 5:
                    action[0] = -1
                # Set current direction
                elif direction == 0:
                    direction = action[1]
                elif len(directions) < 5 and (direction * action[1] < 0 or setting_direction):
                    setting_direction = True
                    x, y, z, w = eval_env.robots[0].get_orientation()
                    q = [x,y,z,w]
                    rotation = R.from_quat(q)
                    rotation_matrix = rotation.as_matrix()
                    forward_vector = rotation_matrix[:, 0]
                    if np.linalg.norm(forward_vector) != 0:
                        forward_vector_normalized = forward_vector / np.linalg.norm(forward_vector) 
                        forward_vector_normalized[2] = 0
                        directions.append(forward_vector_normalized)
                    action[0] = -1
                elif len(directions) >= 5 and not direction_set:
                    direction_set = True
                    vectors[agent][vector_index] =  (action[0]+1)/0.5 * np.mean(directions, axis=0)


                new_observation, reward, done, info = eval_env.step(action)
                x, y, _ = eval_env.get_robot_pose_and_yaw()
                observation = new_observation
                num_steps += 1

                robot_position = eval_env.robots[0].get_position()

                if robot_position[0] >= min_coordinate and robot_position[0] < max_coordinate and robot_position[1] >= min_coordinate and robot_position[1] < max_coordinate:
                    array_pos = pos_to_array(robot_position,grid_width, min_coordinate, min_coordinate, max_coordinate)
                    visited_vectors[array_pos] = True
                
                if done:
                    break
    
            for visited in range(len(visited_vectors)):
                if visited_vectors[visited]:
                    visit_count[visited] += 1

        os.makedirs(streamlines_data_path, exist_ok=True)
        with open(f"{streamlines_data_path}/{agent}.pkl", "wb") as f:
            pickle.dump(vectors, f) 
        os.makedirs(heatmap_data_path, exist_ok=True)
        with open(f"{heatmap_data_path}/{agent}.pkl", "wb") as f:
            pickle.dump(visit_count, f)