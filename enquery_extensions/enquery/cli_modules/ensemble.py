import click

from sb3_extensions.feature_extractors.basic import TaskObsAndScanExtractor
from igibson_extensions.wrapper.env import BaseEnv
from igibson_extensions.wrapper.observation import MinPoolRays
from sb3_extensions.algorithms.ensemble import TD3Ensemble

@click.group(name="ensemble")
def ensemble():
    pass

@ensemble.command()
@click.option('--config', type=str, help='Config path', required=True)
@click.option('--alpha', type=float, help='Action Penalty Weight Alpha', default=0.05)
@click.option('--ensemble_size', type=int, help='Action Penalty Weight Alpha', default=4)
@click.option('--timesteps', type=int, help='Number of timesteps to train for', default=350000)
@click.option('--model_path', type=str, help='Path to raw model', required=True)
@click.option('--buffer_path', type=str, help='Path to raw buffer', required=True)
@click.option('--ensemble_path', type=str, help='Path to save ensemble', required=True)
#@click.option('--account', type=str, help='Filter for account')
def train(config, alpha, ensemble_size, timesteps, model_path, buffer_path, ensemble_path):
    click.echo("Train ensemble")
    train_envs = []
    for t in range(ensemble_size):
        env = BaseEnv(config, 
                    mode="headless", 
                    action_timestep=1 / 5.0, 
                    physics_timestep=1 / 120.0)
        env = MinPoolRays(env)
        env.reset()
        train_envs.append(env)


    policy_kwargs = dict(
        features_extractor_class=TaskObsAndScanExtractor,
    )
    model = TD3Ensemble(ensemble_size, train_envs, policy_kwargs, alpha, raw_model=model_path, buffer_path=buffer_path)
    model.learn(total_timesteps=timesteps)
    model.save(ensemble_path)

    del model
    del train_envs
