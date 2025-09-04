from igibson.tasks.point_nav_random_task import PointNavRandomTask
from igibson.reward_functions.collision_reward import CollisionReward
from igibson.reward_functions.point_goal_reward import PointGoalReward
from igibson.reward_functions.potential_reward import PotentialReward
from igibson_extensions.rewards.timeout_reward import TimeoutReward
from igibson_extensions.rewards.continuous_reward import ContinuousReward

class PointNavTimeoutTask(PointNavRandomTask):
    def __init__(self, env):
        super(PointNavTimeoutTask, self).__init__(env)
        self.reward_functions = [
            PotentialReward(self.config),
            CollisionReward(self.config),
            PointGoalReward(self.config),
            TimeoutReward(self.config),
            ContinuousReward(self.config)
        ]
