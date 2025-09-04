
import os
import sys
from igibson_extensions.wrapper.env import BaseEnv
from igibson_extensions.wrapper.observation import MinPoolRays
from stable_baselines3 import TD3
from igibson_extensions.utils.plotter import TrajectoryPlotter, Trajectory
import numpy as np
import pickle
import copy

from shapely.geometry import LineString, Point
import itertools
from sb3_extensions.buffers.save import *  
sys.modules['sb3_extensions.buffer'] = sys.modules['sb3_extensions.buffers.save']

# Function to split LineString into segments
def line_to_segments(line):
    interpolation_steps = 5

    return [LineString([line.coords[i], line.coords[i + interpolation_steps]]) for i in range(0, len(line.coords) - interpolation_steps - 1, interpolation_steps)]

def num_line_intersection(path):
# Create a LineString from the points
    line = LineString(path)

    # Split the line into segments
    segments = line_to_segments(line)

    # Find intersections
    intersections = []
    for seg1, seg2 in itertools.combinations(segments, 2):
        if seg1.intersects(seg2):
            intersection = seg1.intersection(seg2)
            # Exclude intersections that are just endpoints of segments
            if not isinstance(intersection, Point) or not intersection.equals(seg1.boundary.geoms[0]) and not intersection.equals(seg1.boundary.geoms[1]):
                intersections.append(intersection)

    return len(intersections)


class DemonstrationStorage:
    def __init__(self, config, path_to_models, save_path, load_env=True, mode="gui_interactive"):
        self.models = path_to_models
        if load_env:
            eval_env = BaseEnv(
                config_file=config,
                mode=mode,
                action_timestep=1 / 5.0,
                physics_timestep=1 / 120.0,
            )
            self.eval_env = MinPoolRays(eval_env)
        self.save_path = save_path
        if os.path.exists(save_path):
            with open(save_path, "rb") as f:
                self.trajectories = pickle.load(f)
        else:
            self.trajectories = []

    def filter_trajectories(self, min_trajectories=2):
        distance_start = []
        for trajectory_idx in range(len(self.trajectories)-1, -1, -1):
            distance_start.append(np.linalg.norm(self.trajectories[trajectory_idx]["start"]-self.trajectories[trajectory_idx]["target"]))
            
            for agent_idx in range(len(self.trajectories[trajectory_idx]["agent_trajectories"])-1, -1, -1):
                collisions = [step["collision"] for step in self.trajectories[trajectory_idx]["agent_trajectories"][agent_idx]]
                path = [step["robot_position"] for step in self.trajectories[trajectory_idx]["agent_trajectories"][agent_idx]]
                if any(collisions):
                    self.trajectories[trajectory_idx]["agent_trajectories"].pop(agent_idx)
                elif np.linalg.norm(self.trajectories[trajectory_idx]["agent_trajectories"][agent_idx][-1]["robot_position"]-self.trajectories[trajectory_idx]["target"]) > 1.1:
                    self.trajectories[trajectory_idx]["agent_trajectories"].pop(agent_idx)
                elif num_line_intersection(path) > 1:
                    self.trajectories[trajectory_idx]["agent_trajectories"].pop(agent_idx)
            if len(self.trajectories[trajectory_idx]["agent_trajectories"]) < min_trajectories:
                self.trajectories.pop(trajectory_idx)
    

    def plot_trajectory_pair(self, trajectory_idx, buffer=None):
        trajectory_obj = self.trajectories[trajectory_idx]
        tp = TrajectoryPlotter()
        colors = "brgcmykw"
        for idx, agent_steps in enumerate(trajectory_obj["agent_trajectories"]):
            trajectory_robot = Trajectory(scene_id=self.eval_env.config["scene"])
            trajectory_robot.add_single_human_pos(np.array([[0,0,0]]))
            trajectory_robot.add_goal_pose(trajectory_obj["target"])
            trajectory_robot.show_human = True
            collision = False
            for step in agent_steps:
                if step["collision"]: 
                    collision = True
                trajectory_robot.add_robot_step(np.array([step["robot_position"][0], step["robot_position"][1]]), speed=step["action"][0], human_in_fov=False)
            if collision:
                print(f"{idx} contains collisions")
            tp.add_new_trajectory(trajectory_robot, idx, color=colors[idx%len(colors)])
        
        tp.plot(igibson_scene=None, 
            show_robot_vel=False,
            show_robot_arrows=True,
            show_hum_orn_arrows=False,
            boxes=trajectory_obj["cubes"],
            buffer=buffer
        )

    def add_trajectory(self, trajectory, agents=[]):
        self.trajectories.append(copy.deepcopy(trajectory))
        self.trajectories[-1]["agent_trajectories"] = [trajectory["agent_trajectories"][i] for i in agents]

    def get_box_positions(self, target):
        cubes = []
        target_dist_min = 1.5
        target_dist_max = 7
        for x in range(len(self.eval_env.task.cubes)):
            max_trials = 100
            for _ in range(max_trials):
                _, initial_pos = self.eval_env.scene.get_random_point(floor=self.eval_env.task.floor_num)
                initial_pos[2] = 0
                dist = np.linalg.norm(initial_pos)
                if target_dist_min < dist * 2 < target_dist_max and np.linalg.norm(initial_pos-target) > 3:
                    cubes.append(initial_pos)
                    break
        return cubes
    
    def generate_trajectory_pair(self):


        _ = self.eval_env.reset()
        target_pos = self.eval_env.task.target_pos
        cube_pos = self.get_box_positions(target_pos) # [cube.get_position() for cube in self.eval_env.task.cubes]
        (start, orientation) = self.eval_env.robots[0].get_position_orientation()
        agent_trajectories = {
            "start": start,
            "start_orientation": orientation,
            "target": target_pos,
            "agent_trajectories": [],
            "cubes": cube_pos
        }
        for ensemble in self.models:
            for agent in os.listdir(ensemble):
                print(agent)
                model = TD3.load(os.path.join(ensemble, agent))
                _ = self.eval_env.reset()
                self.eval_env.task.target_pos = target_pos
                self.eval_env.robots[0].set_position(start)
                self.eval_env.robots[0].set_orientation(orientation)
                for idx, cube in enumerate(self.eval_env.task.cubes):
                    cube.set_position(cube_pos[idx])
                observation = self.eval_env.observation(self.eval_env.get_state())
                state = None
                trajectory = []
                while True:
                    action, state = model.predict(observation, state=state)
                    new_observation, reward, done, info = self.eval_env.step(action)
                    x, y, _ = self.eval_env.get_robot_pose_and_yaw()
                    trans_vel, rot_vel = action
                    human_in_fov = False
                    robot_step = {
                        "observation": observation,
                        "new_observation": new_observation,
                        "reward": reward,
                        "robot_position": [x,y,_],
                        "action": action,
                        "collision": len(self.eval_env.collision_links) > 0
                    }
                    trajectory.append(robot_step)
                    observation = new_observation

                    if done:
                        break
                agent_trajectories["agent_trajectories"].append(trajectory)
        self.trajectories.append(agent_trajectories)

    def save(self):
        with open(self.save_path, "wb") as f:
            pickle.dump(self.trajectories, f)