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
from enquery.analysis import generate_streamplot_data



@click.group(name="stream_plot")
def stream_plot():
    pass

@stream_plot.command()
@click.option('--config', type=str, help='Config path', required=True)
@click.option('--model_path', type=str, help='Path to saved models', required=True)
@click.option('--min_coordinate', type=int, default=-5)
@click.option('--max_coordinate', type=int, default=5)
@click.option('--grid_width', type=float, default=0.25)
@click.option('--streamlines_data_path', type=str, required=True)
@click.option('--heatmap_data_path', type=str)
@click.option('--stream_plot_config_path', type=str)
def generate(config, model_path, min_coordinate, max_coordinate, grid_width, streamlines_data_path, heatmap_data_path, stream_plot_config_path):
    generate_streamplot_data(config, model_path, min_coordinate, max_coordinate, grid_width, streamlines_data_path, heatmap_data_path, stream_plot_config_path)