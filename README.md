# RotorPy-VTOL
RotorPY fork with new contributions for VTOL implementation. Made for a configurable 3 rotor VTOL drone with 1 fixed front rotor and 2 tiltable rear rotors.

Gifs show training progression in 15 m/s wind field.

<p align="center"><img src="/media/3Mio_VTOL_train.gif" width="49%"/><img src="/media/15Mio_VTOL_train.gif" width="49%"/></p>

The fork includes a new VTOL vehicle class under rotorpy/vehicles/vtol.py with associated parameters specified in rotorpy/vehicles/vtol_params.py. The drone control posibilities and aerodynamic forces are implemented in rotorpy/vehicles/vtol_class.py, while the drone parameters (weight, inertia, aerodynamic coefficients, ...) are specified in rotorpy/vehicles/vtol_params.py.

The fork also includes a VTOL learning environment in rotorpy/learning/vtol_environments.py as well as a 3 rotor VTOL visualizer in rotorpy/utils/shapes.py

Additionally, code for modelling energy consumption of an electric VTOL drone mission is included in the vtol_energy directory.

# Usage
To use first initialise the environment with the dependencies specified in file "rotorpy-vtol-env.yml".

Then activate it:

$ conda activate rotorpy-vtol-env

Then add the drone configuration parameters in rotorpy/vehicles/vtol_params.py

Now you are ready to use some of the following cases implemented to control the VTOL drone. 

## Simple manual simulations to functionality

The script "examples/simulate_vtol.py", which is a simple short simulation with manual control of the drone to verify the drone behaves as intended. For referece, the additional script "examples/simulate_quad.py" allows for similar manual control of a native rotorpy quad drone. Use this as reference for control and coordinate system logic.

## PPO agent training to learn to hover the VTOL under simulated wind.

Try 
$ python examples/ppo_hover_train_vtol.py

The script "examples/ppo_hover_train_vtol.py" is a learning script to train an RL agent to control the VTOL drone in hover at the origo position under specified wind conditions. This is the main script in the fork for teaching an RL agent to control the VTOL.

The scaffold script "examples/ppo_hover_train_vtol_navigation.py" is intended to teach an RL agent to navigate the drone from A->B. This learning setup has its own environment in rotorpy/learning/vtol_environments_nav.py. It has NOT been tested yet. Use as scaffold for future navigation learning tasks.


# Development Notes 
1. The VTOL visualization has been implemented with status control bars (i.e percent thrust and tilt angles) for VTOL hover traning, but not for navigation training, which is not tested yet. See the gif example.
2. Navigation training somewhat works, but not fully. The reward function needs to be tuned. Currently the drone can reach the target position, but the distance between start and target is not large enough for the drone to need to transition from hover to flight mode. 
3. Areodynamics: Wind drag is implemented in both the normal and batched VTOL class under rotorpy/vehicles/vtol.py
4. Areodynamics: Elevator control and translational lift of the VTOL drone is implemented in the normal VTOL class, but NOT yet in the batched class for RL training. The normal VTOL Class version is used and can be tested with "examples/siumulate_vtol.py" script. Currently the drone can generate lift in foward flight, but only if parameter "C_L_0" is set high in rotorpy/vehicles/vtol_params.py. 
5. Areodynamics: Areodynamic forces are currently simplistic. Parasitic drag and translation lift is implemented. Consider adding additional aerodynamic forces for the VTOL class.
6. There is a coordinate system flip in the VTOL visualization between drone coordinate system and world coordinate system. I.e going from simulation to real-world visualization the y-axis is flipped. This means left / right is flipped in the visualisation gifs. This has been manually modified in the visualization part of rotorpy/learning/vtol_environments.py class to match rear-view perspective right/left in world coordinate system. The logic within the drones own coordinate system is fine and the RL agent can train it to hover. Just be aware of potential flip in meaning of left and right between drone reference and world reference point of view.


# New files
1. rotorpy_env.yml (conda environment)
2. rotorpy/vehicles/vtol.py (Three rotor VTOL vehicle class - drone control possibilities + aerodynamic forces)
3. rotorpy/vehicles/vtol_params.py (Parameters associated with the VTOL vehicle class)
4. rotorpy/learning/vtol_environments.py (VTOL learning environment)
5. rotorpy/learning/vtol_environments_nav.py (early stage untested learning environment for navigating the VTOL from A to B)
6. rotorpy/learning/vtol_reward_functions.py (early stage untested reward functions for navigating the VTOL from A to B)
7. vtol_energy/ (sub-directory with code to model energy usage for simple 2D VTOL missions.)


# Extended files
1. rotorpy/utils/shapes.py (Added VTOL Visualization for the learning environments. This includes the visualizing the tilting rotors as well as thrust percentage bars and current tilt angle bars for each rotor.)
2. rotorpy.learning.learning_utils -> added vtol randomization and handler.
3. rotorpy/wind/default_winds.py/BatchedSinusoidWind -> small fix - updated wind handler

# Removed files
Removed 3 files included in the original Rotorpy directory due to conflicting licenses with existing modules in order to adopt MIT license.
These are files using the third party dependencies cvxopt, tdqm and pymavlink. 
These files are not used by any of the new VTOL scripts and tests.
1. rotorpy/trajectories/minsnap.py (cvxopt)
2. examples/parallel_data_collection.py (tqdm)
3. rotorpy/vehicles/px4_multirotor.py (pymavlink)


# Verification Scripts
1. examples/simulate_quad.py (reference basic control and coordinate system verification script for quad. Manually force control of the vehicle and see what happens.)
2. examples/simulate_vtol.py (reference basic control and coordinate system verification script for vtol. Manually force control of the vehicle and see what happens.)


# Training Scripts
1. examples/ppo_hover_train_vtol.py (main learning script to train an RL agent to control the VTOL drone in hover at the origo position under specified wind conditions)
2. examples/ppo_hover_train_vtol_navigation.py (early scaffold and test of navigation A-->B. Not fully evaluated and tested yet)


## License
Copyright © 2026 Danmarks Tekniske Universitet (DTU). The new contributions added in this fork are licensed under the MIT License (see LICENSE.md file).

## Acknowledgement
Industry Fund, Denmark
<p align="center"><img src="/media/IF.png" width="10%"/></p>

---

# RotorPy
A Python-based multirotor simulation environment with aerodynamic wrenches, useful for education and research in estimation, planning, and control for UAVs.
<p align="center"><img src="/media/double_pillar.gif" width="32%"/><img src="/media/gusty.gif" width="32%"/><img src="/media/minsnap.gif" width="32%"/></p>

**NEW in `v3.0`**: RotorPy now includes a fast (non-photorealistic) camera sensor for developing and testing vision algorithms (visual odometry, vision-based policies, etc.). Check out the new examples: [`camera_demo.py`](/examples/camera_demo.py), [`camera_visualization.py`](/examples/camera_visualization.png), and  [`visual_servoing_policy.py`](/examples/visual_servoing_policy.py).
<p align="center"><img src="/media/camera_demo.gif" width="50%"/><img src="/media/visual_servoing_example.gif" width="50%">
<p align="center"><img src="/media/camera_highlight.png" width="100%">

World blocks can now carry visual features: 3D points with RGB colors and optional descriptor vectors. The new `PinholeCamera` sensor projects those features into an image using the standard pinhole + distortion model. `BatchedPinholeCamera` renders images for many UAVs in parallel. 

## Purpose and Model Scope
The original focus of this simulator was on accurately simulating rotary-wing UAV dynamics using lumped parameter representations of the aerodynamics, primarily for graduate level course design and exploratory research. These aerodynamic effects, outlined in [`rotorpy/vehicles/README.md`](/rotorpy/vehicles/README.md), are negligible at hover in still air; however, as relative airspeed increases (e.g. for aggressive maneuvers or in the presence of high winds), they quickly become noticeable and force the student/researcher to reconcile with them. 

As RotorPy continues to grow, the focus is now on building a sufficiently realistic dynamics simulator that can also scale to quickly generate extremely large datasets as a tool for deep learning, reinforcement learning, and Monte Carlo studies on existing (or new!) algorithms in estimation, planning, and control. 

The engine is designed from the bottom up to be lightweight, easy to install with very limited dependencies or requirements, and interpretable to anyone with basic working knowledge of Python. The intent is for users to gain intuition about UAV dynamics and learn how to develop control and/or estimation algorithms for rotary wing vehicles especially in the presence of aerodynamic wrenches and strong winds. 

We hope that this repository will be a helpful resource for educators and researchers. 

# Installation

RotorPy can be installed using `pip`:

```bash
pip install rotorpy 
```

This will install the minimum packages to run the most basic version of the simulator. But to get the most of RotorPy you may want to consider...

```bash
pip install rotorpy.[all]       # the complete package, includes everything below too
pip install rotorpy.[testing]   # if you're planning on developing and need to run the testing suite
pip install rotorpy.[batched]   # for the batched (parallelized) environments
pip install rotorpy.[learning]  # for learning with the gymnasium environment
pip install rotorpy.[px4]       # for integration with PX4
```

For other tagged versions, see `pyproject.toml`. It's an evolving thing.

# Usage

There are a few example scripts found in `rotorpy/examples/` that demonstrate how to use RotorPy in a variety of ways including for Monte Carlo evaluations, reinforcement learning, swarms, and even visual servoing (as of `v3.0`). 

#### Regular usage
A good place to start would be to reference the `rotorpy/examples/basic_usage.py` script. It goes through the necessary imports and how to create and execute an instance of the base simulation environment. 
 
At minimum the simulator requires vehicle, controller, and trajectory objects. The vehicle (and potentially the controller) is parameterized by a unique parameter file, such as `rotorpy/vehicles/hummingbird_params.py`. There is also the option to specify your own IMU, world bounds, and how long you would like to run the simulator for. 

The output of the simulator is a dictionary containing a time vector and the time histories of all the vehicle's states, inputs, and measurements.

Below is a minimum working example: 

```python
import numpy as np
from rotorpy.environments import Environment
from rotorpy.vehicles.multirotor import Multirotor
from rotorpy.vehicles.crazyflie_params import quad_params
from rotorpy.controllers.quadrotor_control import SE3Control
from rotorpy.trajectories.lissajous_traj import TwoDLissajous
from rotorpy.wind.default_winds import SinusoidWind

sim_instance = Environment(vehicle=Multirotor(quad_params),           # vehicle object, must be specified. 
                           controller=SE3Control(quad_params),        # controller object, must be specified.
                           trajectory=TwoDLissajous(),                # trajectory object, must be specified.
                           wind_profile=SinusoidWind(),               # OPTIONAL: wind profile object, if none is supplied it will choose no wind. 
                           sim_rate     = 100,                        # OPTIONAL: The update frequency of the simulator in Hz. Default is 100 Hz.
                           camera       = None,                       # OPTIONAL: camera sensor object, by default won't use the camera if none is supplied.
                           imu          = None,                       # OPTIONAL: imu sensor object, if none is supplied it will choose a default IMU sensor.
                           mocap        = None,                       # OPTIONAL: mocap sensor object, if none is supplied it will choose a default mocap.  
                           estimator    = None,                       # OPTIONAL: estimator object
                           world        = None,                       # OPTIONAL: the world, same name as the file in rotorpy/worlds/, default (None) is empty world
                           safety_margin= 0.25                        # OPTIONAL: defines the radius (in meters) of the sphere used for collision checking
                       )

x0 = {'x': np.array([0,0,0]),
      'v': np.zeros(3,),
      'q': np.array([0, 0, 0, 1]), # [i,j,k,w]
      'w': np.zeros(3,),
      'wind': np.array([0,0,0]),  # Since wind is handled elsewhere, this value is overwritten
      'rotor_speeds': np.array([1788.53, 1788.53, 1788.53, 1788.53])}
sim_instance.vehicle.initial_state = x0

# The results are a dictionary containing the relevant state, input, and measurements vs time.
results = sim_instance.run(t_final      = 20,       # The maximum duration of the environment in seconds
                           use_mocap    = False,       # Boolean: determines if the controller should use the motion capture estimates. 
                           terminate    = False,       # Boolean: if this is true, the simulator will terminate when it reaches the last waypoint.
                           plot            = True,     # Boolean: plots the vehicle states and commands   
                           plot_mocap      = True,     # Boolean: plots the motion capture pose and twist measurements
                           plot_estimator  = True,     # Boolean: plots the estimator filter states and covariance diagonal elements
                           plot_imu        = True,     # Boolean: plots the IMU measurements
                           animate_bool    = True,     # Boolean: determines if the animation of vehicle state will play. 
                           animate_wind    = True,    # Boolean: determines if the animation will include a scaled wind vector to indicate the local wind acting on the UAV. 
                           verbose         = True,     # Boolean: will print statistics regarding the simulation. 
                           fname   = None # Filename is specified if you want to save the animation. The save location is rotorpy/data_out/. 
                    )

```
#### Batched Simulations
RotorPy includes a batched environment which can simulate multiple drones in parallel on CPU or GPU. For simulations of >1000 drones, we have observed speedups of 25x purely on CPU compared to simulating all drones sequentially. We have also implemented batched versions of existing control, trajectory, sensor, and wind classes. See [`examples/batched_simulation.py`](/examples/batched_simulation.py) for how to use the batched simulation, and [`examples/benchmark_batched_simulation.py`](/examples/benchmark_batched_simulation.py) to measure the speedup on your own system.

#### Reinforcement Learning
RotorPy includes a custom Gymnasium environment, `QuadrotorEnv`, which is a stripped down version of the regular simulation environment intended for applications in reinforcement learning. `QuadrotorEnv` features all the aerodynamics and motor dynamics, but also supports different control abstractions ranging from high level velocity vector commands all the way down to direct individual motor speed commands. This environment also allows the user to specify their own reward function. 

For an example of how to interface with this environment, see `rotorpy/examples/gymnasium_basic_usage.py`. You can also see an example of training a quadrotor to hover using this environment in `rotorpy/examples/ppo_hover_train.py` and `rotorpy/examples/ppo_hover_eval.py`. 

You can find this new environment in the `rotorpy/learning/` module. 

#### And much more
RotorPy is intended to be flexible to support the aerial robotics field as it expands. Explore the examples in this repository and [citations](https://scholar.google.com/scholar?oi=bibs&hl=en&cites=17472125763442225756) to see the many ways RotorPy can be used to learn more about aerial robotics. 

# Development

It is rather straightforward if you would like to add more tracking methods into the simulator. For instance, if you'd like to add a new trajectory generator or a new controller, we've added respective templates that you can use under `rotorpy/trajectories/` and `rotorpy/controllers/` to help structure your code appropriately. If you'd like to add your own wind field, you can add a new class in `rotorpy/wind/` following the template there. 

As for adding more core functionality (e.g., sensors, new vehicle dynamics, animations, etc.), those require a bit more effort to make sure that all the inputs and outputs are set up accordingly. One piece of advice is that the main loop occurs in `rotorpy/simulate.py`. Under the `while` loop, you can see the process by which the vehicle dynamics, trajectory generator, IMU sensor, and controller interface with each other. 


# Citation

If you use RotorPy for your work please cite our companion workshop paper contributed to the [RS4UAVs Workshop at ICRA 2023](https://imrclab.github.io/workshop-uav-sims-icra2023/): 

```
@article{folk2023rotorpy,
  title={{RotorPy}: A Python-based Multirotor Simulator with Aerodynamics for Education and Research},
  author={Folk, Spencer and Paulos, James and Kumar, Vijay},
  journal={arXiv preprint arXiv:2306.04485},
  year={2023}
}
```

See how academics have been using RotorPy: 
[![Citations](https://img.shields.io/badge/Citations-Google%20Scholar-green?logo=googlescholar)](https://scholar.google.com/scholar?oi=bibs&hl=en&cites=17472125763442225756)

# Acknowledgements

We would like to acknowledge [Jimmy Paulos](https://github.com/jpaulos) who wrote the majority of the underlying engine for RotorPy, and the teaching assistants who contributed code to the initial version of this simulator, especially [Dan Mox](https://github.com/danmox), [Laura Jarin-Lipschitz](https://github.com/ljarin), [Rebecca Li](https://github.com/rebeccali), [Shane Rozen-Levy](https://github.com/ShaneRozenLevy), [Xu Liu](https://github.com/XuRobotics), [Yuezhan Tao](https://github.com/tyuezhan), [Yu-Ming Chen](https://github.com/yminchen), and [Fernando Cladera](https://github.com/fcladera). 
