import click
import requests

from stable_baselines3.common.evaluation import evaluate_policy
from sb3_extensions.feature_extractors.basic import TaskObsAndScanExtractor
from igibson_extensions.wrapper.env import BaseEnv
from igibson_extensions.wrapper.observation import MinPoolRays
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
import numpy as np
from sb3_extensions.buffers.save import SaveRewardReplayBuffer

@click.group(name="raw_model")
def raw_model():
    pass

@raw_model.command()
@click.option('--config', type=str, help='Config path', required=True)
@click.option('--timesteps', type=int, help='Number of timesteps to train for', default=350000)
@click.option('--lr', type=float, help='Learning rate', default=0.0001)
@click.option('--model_path', type=str, help='Path to save model')
@click.option('--buffer_path', type=str, help='Path to save buffer')
#@click.option('--account', type=str, help='Filter for account')
def train(config, timesteps, lr, model_path, buffer_path):
    click.echo("Train raw mdoel")
    click.echo(f"Using config: {config}")

    env = BaseEnv(config_file=config, 
                mode="headless", 
                action_timestep=1 / 5.0, 
                physics_timestep=1 / 120.0)
    env = MinPoolRays(env)
    env.reset()

    policy_kwargs = dict(
        features_extractor_class=TaskObsAndScanExtractor,
    )
    n_actions = env.action_space.shape[-1]
    action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))

    model = TD3("MultiInputPolicy", env, verbose=1, action_noise=action_noise, learning_rate=lr, learning_starts=1000, replay_buffer_class=SaveRewardReplayBuffer, policy_kwargs=policy_kwargs)

    model.learn(timesteps)

    model.save(model_path)
    model.save_replay_buffer(buffer_path)

@raw_model.command()
@click.option('--config', type=str, help='Config path', required=True)
@click.option('--model_path', type=str, help='Path to save model')
@click.option('--eval_episodes', type=int, help='Number of evaluation episodes', default=20)
@click.option('--interactive', type=bool, help='Number of evaluation episodes', default=True)
def eval(config, model_path, eval_episodes, interactive):
    click.echo("Eval raw model")
    eval_env = BaseEnv(
        config_file=config,
        mode="gui_interactive" if interactive else "headless",
        action_timestep=1 / 5.0,
        physics_timestep=1 / 120.0,
    )
    eval_env = MinPoolRays(eval_env)

    model = TD3.load(model_path)
    #model = TD3.load("checkpoints/rl_model_20000_steps")
    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=eval_episodes)
    click.echo(f"Mean reward: {mean_reward} +/- {std_reward:.2f}")