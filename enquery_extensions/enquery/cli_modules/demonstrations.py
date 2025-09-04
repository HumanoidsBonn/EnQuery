
import click
from enquery.storage import DemonstrationStorage
import logging

@click.group(name="demonstrations")
def demonstrations():
    pass
@demonstrations.command()
@click.option('--config', type=str, help='Config path', required=True)
@click.option('--ensemble_path', type=str, help='Path to saved models', required=True)
@click.option('--demonstrations_path', type=str, help='Path to store demonstrations')
@click.option('--episodes', type=int, help='Number of episodes', default=20)
def generate(config, ensemble_path, demonstrations_path, episodes):
    logging.basicConfig(level=logging.INFO)
    buffer = DemonstrationStorage(config=config, path_to_models=[ensemble_path], save_path=demonstrations_path)
    for _ in range(episodes):
        buffer.generate_trajectory_pair()
    buffer.save()