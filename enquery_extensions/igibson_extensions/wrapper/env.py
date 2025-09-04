from igibson.envs.igibson_env import iGibsonEnv
from igibson.tasks.dummy_task import DummyTask
from igibson.tasks.dynamic_nav_random_task import DynamicNavRandomTask
from igibson.tasks.interactive_nav_random_task import InteractiveNavRandomTask
from igibson.tasks.point_nav_fixed_task import PointNavFixedTask
from igibson.tasks.point_nav_random_task import PointNavRandomTask
from igibson.tasks.reaching_random_task import ReachingRandomTask
from igibson.tasks.room_rearrangement_task import RoomRearrangementTask

from igibson_extensions.tasks.point_nav_timeout import PointNavTimeoutTask
from igibson_extensions.tasks.point_nav_center_obstacle import PointNavCenterObstacle
from igibson.objects.cube import Cube

class BaseEnv(iGibsonEnv):
    def __init__(
            self,
            config_file,
            *args,
            **kwargs,
    ):
        super().__init__(config_file, *args, **kwargs)
    def get_robot_pose_and_yaw(self):
        pos = self.robots[0].get_position()
        orn = self.robots[0].get_orientation()
        return pos[0], pos[1], orn[2]

    def load_task_setup(self):
        """
        Load task setup.
        """
        self.initial_pos_z_offset = self.config.get("initial_pos_z_offset", 0.1)
        # s = 0.5 * G * (t ** 2)
        drop_distance = 0.5 * 9.8 * (self.action_timestep**2)
        assert drop_distance < self.initial_pos_z_offset, "initial_pos_z_offset is too small for collision checking"

        # ignore the agent's collision with these body ids
        self.collision_ignore_body_b_ids = set(self.config.get("collision_ignore_body_b_ids", []))
        # ignore the agent's collision with these link ids of itself
        self.collision_ignore_link_a_ids = set(self.config.get("collision_ignore_link_a_ids", []))

        # discount factor
        self.discount_factor = self.config.get("discount_factor", 0.99)

        # domain randomization frequency
        self.texture_randomization_freq = self.config.get("texture_randomization_freq", None)
        self.object_randomization_freq = self.config.get("object_randomization_freq", None)

        # task
        if "task" not in self.config:
            self.task = DummyTask(self)
        elif self.config["task"] == "point_nav_fixed":
            self.task = PointNavFixedTask(self)
        elif self.config["task"] == "point_nav_random":
            self.task = PointNavRandomTask(self)
        elif self.config["task"] == "interactive_nav_random":
            self.task = InteractiveNavRandomTask(self)
        elif self.config["task"] == "dynamic_nav_random":
            self.task = DynamicNavRandomTask(self)
        elif self.config["task"] == "reaching_random":
            self.task = ReachingRandomTask(self)
        elif self.config["task"] == "room_rearrangement":
            self.task = RoomRearrangementTask(self)
        # ==============================================================================
        # Our own tasks go here:
        # ==============================================================================
        elif self.config["task"] == "point_nav_timeout":
            self.task = PointNavTimeoutTask(self)
        elif self.config["task"] == "point_nav_pedestrian":
            self.task = PointNavCenterObstacle(self)
        self.task.reset(self)


class VisualizeEnv(BaseEnv):
    def __init__(
            self,
            config_file,
            *args,
            **kwargs,
    ):
        super().__init__(config_file, *args, **kwargs)

    def clear_visualization(self):
        for marker in self.task.visual_markers_blue:
            marker.set_position([0,0,-20])
        for marker in self.task.visual_markers_red:
            marker.set_position([0,0,-20])
            
    def visualize_path(self, path, path_id):
        assert(type(self.task) == PointNavCenterObstacle)
        for marker_idx, idx in enumerate(range(0,len(path)-1,20)):
            if path_id == 0:
                self.task.visual_markers_blue[marker_idx].set_position(path[idx])
            else:
                self.task.visual_markers_red[marker_idx].set_position(path[idx])
            

    