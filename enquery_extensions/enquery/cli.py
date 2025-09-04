import click

from .cli_modules import raw_model
from .cli_modules import ensemble
from .cli_modules import stream_plot
from .cli_modules import demonstrations
@click.group()
def cli():
    pass

cli.add_command(raw_model.raw_model)
cli.add_command(ensemble.ensemble)
cli.add_command(stream_plot.stream_plot)
cli.add_command(demonstrations.demonstrations)
def main():
    cli()