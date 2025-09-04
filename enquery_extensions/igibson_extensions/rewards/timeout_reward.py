from igibson.reward_functions.reward_function_base import BaseRewardFunction


class TimeoutReward(BaseRewardFunction):
    """
    Penalty for timeout after max_step
    """
    def __init__(self, config):
        super(TimeoutReward, self).__init__(config)
        self.timeout_reward = self.config.get("timeout_reward", -20.0)
        self.max_step = self.config.get("max_step", 500)


    def get_reward(self, task, env):
        """
        Reward is proportional to the potential difference between
        the current and previous timestep

        :param task: task instance
        :param env: environment instance
        :return: reward
        """
        done = env.current_step >= self.max_step - 1
        reward = self.timeout_reward if done else 0.0
        return reward
