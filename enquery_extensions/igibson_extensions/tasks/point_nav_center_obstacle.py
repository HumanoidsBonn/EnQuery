from igibson.tasks.point_nav_random_task import PointNavRandomTask
from igibson.reward_functions.collision_reward import CollisionReward
from igibson.reward_functions.point_goal_reward import PointGoalReward
from igibson.reward_functions.potential_reward import PotentialReward
from igibson_extensions.rewards.timeout_reward import TimeoutReward
from igibson_extensions.rewards.continuous_reward import ContinuousReward
from igibson_extensions.rewards.cycle_reward import CycleReward
from igibson.utils.utils import cartesian_to_polar, l2_distance, rotate_vector_3d, restoreState
from igibson_extensions.objects.pedestrian import Pedestrian
from igibson.objects.cube import Cube
from igibson.objects.visual_marker import VisualMarker


import numpy as np
import random 

import copy
import pybullet as p
class PointNavCenterObstacle(PointNavRandomTask):
    def __init__(self, env):
        super(PointNavCenterObstacle, self).__init__(env)
        self.num_pedestrians = self.config.get(
            'num_pedestrians', 1)
        self.pedestrian_pos_noise = self.config.get(
            'pedestrian_pos_noise', 1.0)
        self.num_boxes = self.config.get('num_boxes', 4)
        self.pedestrians = self.load_pedestrians(env)
        self.hidden_pedestrians = False
        self.save_id = None
        self.env = env
        self.avoid_poses = list()
        self.goal_format = self.config.get("goal_format", "polar")
        self.reward_functions = [
            CollisionReward(self.config),
            PointGoalReward(self.config),
            TimeoutReward(self.config),
            ContinuousReward(self.config),
            CycleReward(self.config)
        ]
        self.cubes = self.load_boxes(env)
        self.visual_markers_red = self.load_markers(env, color=[1,0,0,1])
        self.visual_markers_blue = self.load_markers(env, color=[0,0,1,1])

    def get_task_obs(self, env):
        """
        Get task-specific observation, including goal position, current velocities, etc.

        :param env: environment instance
        :return: task-specific observation
        """
        # Direction to goal
        # =================================================================================
        goal_pose = self.global_to_local(env, self.target_pos)[:2]
        if self.goal_format == "polar":
            goal_pose = np.array(cartesian_to_polar(goal_pose[0], goal_pose[1]))
            # goal_pose = np.array([goal_pose[1]])  # ditch distance, only angle

        # Direction to human
        # =================================================================================
        assert len(self.pedestrians) in [1], "Task observation space designed only for one human!"
        ped = self.pedestrians[0]
        human_pose = self.global_to_local(env, ped.get_position())[:2]
        if self.goal_format == "polar":
            human_pose = np.array(cartesian_to_polar(human_pose[0], human_pose[1]))

        # Merging
        # =================================================================================
        task_obs = np.concatenate((
            goal_pose,
            human_pose,
        ))

        linear_velocity = rotate_vector_3d(env.robots[0].get_linear_velocity(), *env.robots[0].get_rpy())[0]
        angular_velocity = rotate_vector_3d(env.robots[0].get_angular_velocity(), *env.robots[0].get_rpy())[2]
        task_obs = np.append(task_obs, [linear_velocity, angular_velocity])

        return task_obs

    def reset_scene(self, env):
        ret_value = super().reset_scene(env)
        for cube in self.cubes:
            pos = self.get_position_for_box(env)
            cube.set_position(pos)
        return ret_value
    
    def reset_agent(self, env, disable_sample=False, demo_reset_call=False):
        """
        Reset robot initial pose.
        Sample initial pose and target position, check validity, and land it.

        :param env: environment instance
        """

        self.reset_agent_poses(env)
        self.reset_pedestrians(env)

        # We need to land the agent once more, as the state has been reset.
        env.land(env.robots[0], self.initial_pos, self.initial_orn)

    def reset_pedestrians(self, env):
        """
        Reset the poses of pedestrians to have no collisions with the scene or the robot and set waypoints to follow

        :param env: environment instance
        """
        for ped_id, (ped,) in enumerate(zip(self.pedestrians,)):
            ped_initial_pos = self.sample_pedestrian_pose(env, ped_id)
            ped.dynamic = False

            ped_initial_orn = p.getQuaternionFromEuler(ped.default_orn_euler)

            ped.set_position(ped_initial_pos)
            ped.set_orientation(ped_initial_orn)


    def sample_pedestrian_pose(self, env, ped_id, avoid_pose=None, independent_save_state=False):
        """
        Sample a new initial position for pedestrian with ped_id.
        The inital position is sampled randomly until the position is
        at least |self.orca_radius| away from all other pedestrians' initial
        positions and the robot's initial position.
        """
        remove_state = False
        if self.save_id is None or independent_save_state:
            state_id = p.saveState()
            remove_state = True
        else:
            state_id = self.save_id

        success = False
        max_trials = 200
        for i in range(max_trials):

            # Get pose just in between robot start and goal with some random noise.
            # ======================================================================
            initial_pos = (self.target_pos - self.initial_pos) / 2 + self.initial_pos
            # pos_noise = np.random.normal(0.0, self.pedestrian_pos_noise, initial_pos.shape)
            # pos_noise[2] = 0.0
            # initial_pos += pos_noise

            initial_pos_w_z = copy.deepcopy(initial_pos)
            initial_pos_w_z[2] = 0.05

            # Check if valid starting point!
            reset_success = env.test_valid_position(
                    self.pedestrians[ped_id],
                    initial_pos_w_z,
                    orn=self.pedestrians[ped_id].default_orn_euler,
                    ignore_self_collision=True
            )
            restoreState(state_id)

            if not reset_success:
                continue
            success = True
            break



        initial_pos[2] = 0.2

        # TODO Remove before flight?
        if remove_state:
            p.removeState(state_id)

        self.pedestrians[ped_id].pos = initial_pos
        self.avoid_poses.append(initial_pos)
        return initial_pos


    def reset_agent_poses(self, env):
        """
        Reset robot initial pose.
        Sample initial pose and target position, check validity, and land it.

        :param env: environment instance
        """
        env.robots[0].reset()
        max_trials = 200

        remove_state = False
        if self.save_id is None:
            state_id = p.saveState()
            remove_state = True
        else:
            state_id = self.save_id

        for i in range(max_trials):

            # Old sampling routine
            _, initial_orn, _ = self.sample_initial_pose_and_target_pos(env)

            # new sampling routing
            max_trials = 100
            for _ in range(max_trials):
                _, initial_pos = env.scene.get_random_point(floor=self.floor_num)
                dist = np.linalg.norm(initial_pos)
                if self.target_dist_min < dist * 2 < self.target_dist_max:
                    break
            target_pos = - initial_pos

            reset_success = env.test_valid_position(
                env.robots[0], initial_pos, initial_orn, ignore_self_collision=True
            ) and env.test_valid_position(env.robots[0], target_pos, ignore_self_collision=True)

            restoreState(state_id)
            if reset_success:
                break

        if remove_state:
            p.removeState(state_id)

        self.target_pos = target_pos
        self.initial_pos = initial_pos
        self.initial_orn = initial_orn

        env.land(env.robots[0], self.initial_pos, self.initial_orn)

    def get_position_for_box(self, env):
        max_trials = 100
        for _ in range(max_trials):
            _, initial_pos = env.scene.get_random_point(floor=self.floor_num)
            initial_pos[2] = 0
            dist = np.linalg.norm(initial_pos)
            if self.target_dist_min < dist * 2 < self.target_dist_max and np.linalg.norm(initial_pos-self.target_pos) > 3:
                return initial_pos
        return None
    
    def load_boxes(self, env):
        cubes = []

        for _ in range(self.num_boxes):
            max_trials = 100
            pos = self.get_position_for_box(env)
            dim=[0.5, 0.5, 0.5]
            cube = Cube(pos, dim, mass=0)
            cube.load(env.simulator)
            cube.set_position(pos)
            cubes.append(cube)
        return cubes

    def load_markers(self, env, color=[1,1,1,1]):
        markers = []
        for _ in range(100):
            max_trials = 100
            pos = [0, 0, -10]
            marker = VisualMarker(rgba_color=color, radius=0.1)
            marker.load(env.simulator)
            marker.set_position(pos)
            markers.append(marker)
        return markers
     
    def load_pedestrians(self, env):
        """
        Load pedestrians

        :param env: environment instance
        :return: a list of pedestrians
        """
        weg = 0#0.5
        scale = 0#2.
        pedestrians = []
        for i in range(self.num_pedestrians):
            ped = Pedestrian(
                style=1,
                pos=[weg+(i*scale), weg+(i*scale), 0.],
                exclude_from_physics=True,
                dynamic=True,
                class_id=398
            )

            env.simulator.import_object(ped)
            pedestrians.append(ped)

        return pedestrians
