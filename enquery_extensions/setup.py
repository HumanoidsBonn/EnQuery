from setuptools import setup, find_packages
import os
import shutil

setup(
    name='enquery_extensions',
    version='0.1.0',
    packages=find_packages(),
    install_requires=[],
    author='Florian Seiler',
    entry_points={
        'console_scripts': [
            'enquery=enquery.cli:main',
        ],
    },
    author_email='fseiler@uni-bonn.de',
    description='Extensions to iGibson and SB3 required for EnQuery'
)