from setuptools import setup

setup(name='fetch-block-construction',
	version='0.0.1',
	install_requires=['gym==0.17.3', 'mujoco>=4.1,<4.2', 'numpy'],
	extras_require={'test': ['pytest', 'pytest-timeout']},
    include_package_data=True,
)
