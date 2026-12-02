"""
VTOL Environment for Reinforcement Learning - Navigation Version
Adapted from QuadrotorEnv for 3-rotor VTOL with tiltable rear rotors.
Modified to support point-to-point navigation tasks.
"""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import warnings
from copy import deepcopy

from rotorpy.world import World
from rotorpy.learning.quadrotor_reward_functions import vec_hover_reward
from rotorpy.learning.vtol_reward_functions import vec_navigation_reward


from rotorpy.utils.shapes import Quadrotor, VTOLVisualLinesTilt
from rotorpy.learning.learning_utils import crazyflie_randomizations, update_vehicle_params

import gymnasium as gym
from stable_baselines3.common.vec_env import VecEnv
from gymnasium import spaces

import imageio

# Import batched VTOL 
from rotorpy.vehicles.vtol import BatchedVTOLParams, BatchedVTOL


DEFAULT_RESET_OPTIONS = {
    'initial_states': 'random',
    'pos_bound': 2,
    'vel_bound': 0,
    'params': 'fixed',
    'randomization_ranges': {},
    'min_goal_distance': 15.0,
    'max_goal_distance': 25.0,
    'goal_height_range': (-2, 2),
}


def _minmax_scale(x, min_values, max_values):
    """Scale array from [-1, 1] to [min_values, max_values]."""
    x_scaled = np.clip((x+1)/2 * (max_values - min_values) + min_values, min_values, max_values)
    return x_scaled


class VTOLEnv(VecEnv):
    """
    VTOL environment for reinforcement learning with navigation support.
    
    Features:
    - 3 rotors (1 fixed front, 2 tiltable rear)
    - Control modes: 'cmd_motor_speeds_and_tilts', 'cmd_motor_thrusts_and_tilts'
    - Supports batched parallel simulation for efficient RL training
    - Goal position tracking for navigation tasks
    
    Parameters:
        num_envs: Number of parallel environments
        initial_states: Initial state dict with batched tensors
        control_mode: Control abstraction (see metadata)
        reward_fn: Reward function (must return shape (num_envs,))
        vtol_params: VTOL parameters (dict or BatchedVTOLParams)
        device: torch.device for computation
        max_time: Maximum episode duration
        world: World object for bounds
        sim_rate: Simulation frequency (Hz)
        aero: Enable aerodynamics
        render_mode: Rendering mode
        render_fps: Rendering FPS
        reset_options: Default reset options
    """
    
    metadata = {
        "render_modes": ["None", "3D", "console", "debug"],
        "render_fps": 100,
        "num_vtols_to_render": 1,
        "control_modes": ['cmd_motor_speeds_and_tilts', 'cmd_motor_thrusts_and_tilts']
    }
    
    def __init__(self,
                 num_envs,
                 initial_states,
                 control_mode='cmd_motor_speeds_and_tilts',
                 reward_fn=vec_hover_reward,
                 vtol_params=None,
                 device=torch.device('cpu'),
                 max_time=10,
                 wind_profile=None,
                 world=None,
                 sim_rate=100,
                 aero=True,
                 render_mode="None",
                 render_fps=30,
                 fig=None,
                 ax=None,
                 color=None,
                 reset_options=DEFAULT_RESET_OPTIONS,):
        
        self.num_envs = num_envs
        self.device = device
        self.num_vtols_to_render = self.metadata['num_vtols_to_render']
        
        # Validate and prepare initial states
        required_keys = ('x', 'v', 'q', 'w', 'wind', 'rotor_speeds', 'rotor_angles')
        assert all(key in initial_states for key in required_keys), \
            f"initial_states must contain keys: {required_keys}"
        
        for key in initial_states.keys():
            if not isinstance(initial_states[key], torch.Tensor):
                initial_states[key] = torch.from_numpy(initial_states[key])
            if initial_states[key].ndim == 1:
                initial_states[key] = initial_states[key].unsqueeze(0)
            initial_states[key] = initial_states[key].to(device).double()
        
        self.initial_states = deepcopy(initial_states)
        self.vehicle_states = deepcopy(initial_states)
        
        # NEW: Goal position tracking for navigation
        self.goal_position = torch.zeros(self.num_envs, 3, device=device).double()
        self.prev_dist_to_goal = torch.zeros(self.num_envs, device=device).double()
        
        # Construct BatchedVTOLParams
        if vtol_params is None:
            raise ValueError("vtol_params must be provided")
        
        if type(vtol_params) == dict:
            self.vtol_params = BatchedVTOLParams(
                [vtol_params for _ in range(num_envs)],
                num_envs,
                device=self.device
            )
        elif isinstance(vtol_params, BatchedVTOLParams):
            self.vtol_params = vtol_params
        else:
            raise ValueError("vtol_params must be dict or BatchedVTOLParams")
        
        assert control_mode in self.metadata["control_modes"], \
            f"control_mode must be one of {self.metadata['control_modes']}"
        self.control_mode = control_mode
        
        self.sim_rate = sim_rate
        self.t_step = 1 / self.sim_rate
        self.reward_fn = reward_fn


        self.render_fps = self.metadata["render_fps"] 

        # Create batched VTOL
        self.vtols = BatchedVTOL(
            batched_params=self.vtol_params,
            num_vtols=self.num_envs,
            initial_states=initial_states,
            device=self.device,
            control_abstraction=control_mode,
            aero=aero,
            integrator="rk4"
        )
        
        self.t = np.zeros(self.num_envs)
        self.max_time = max_time
        
        # MODIFIED: Observation space now includes goal position
        # [x(3), v(3), q(4), w(3), rotor_angles(2), goal(3)] = 18
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32
        )
        
        # Action space depends on control mode
        if self.control_mode == 'cmd_motor_speeds_and_tilts':
            # [front_speed, right_speed, left_speed, right_tilt, left_tilt]
            self.action_space = spaces.Box(
                low=-1, high=1, shape=(5,), dtype=np.float32
            )
        elif self.control_mode == 'cmd_motor_thrusts_and_tilts':
            # [front_thrust, right_thrust, left_thrust, right_tilt, left_tilt]
            self.action_space = spaces.Box(
                low=-1, high=1, shape=(5,), dtype=np.float32
            )
        
        # Get min/max values for action scaling
        self.rotor_speed_max = self.vtol_params.rotor_speed_max.cpu().numpy()
        self.rotor_speed_min = self.vtol_params.rotor_speed_min.cpu().numpy()
        
        # Compute thrust limits
        self.max_thrust_front = self.vtol_params.k_eta_front.cpu().numpy() * self.rotor_speed_max**2
        self.min_thrust_front = self.vtol_params.k_eta_front.cpu().numpy() * self.rotor_speed_min**2
        self.max_thrust_rear = self.vtol_params.k_eta_rear.cpu().numpy() * self.rotor_speed_max**2
        self.min_thrust_rear = self.vtol_params.k_eta_rear.cpu().numpy() * self.rotor_speed_min**2
        
        # Tilt angle limits
        self.servo_min = self.vtol_params.servo_min.cpu().numpy()
        self.servo_max = self.vtol_params.servo_max.cpu().numpy()
        
        # Render setup
        if render_mode.lower() == 'human':
            render_mode = '3D'
        self.render_mode = [render_mode] * self.num_envs
        self.reward = np.zeros(self.num_envs)
        
        # World
        if world is None:
            wbound = 8
            self.world = World.empty((-wbound, wbound, -wbound, wbound, -wbound, wbound))
        else:
            self.world = world
        
        # Wind
        if wind_profile is None:
            from rotorpy.wind.default_winds import BatchedNoWind
            self.wind_profile = BatchedNoWind(num_drones=num_envs)
        else:
            self.wind_profile = wind_profile
        
        # Rendering setup
        if render_mode == '3D':
            warnings.warn("3D rendering in vectorized environment may be slow during training.")
            if fig is None and ax is None:
                self.fig = plt.figure('VTOL Visualization')
                self.ax = self.fig.add_subplot(projection='3d')
            else:
                self.fig = fig
                self.ax = ax
            colors = list(mcolors.CSS4_COLORS) if color is None else [color]

            self.vtol_objs = [
                VTOLVisualLinesTilt(self.ax, wind=True, color=np.random.choice(colors), wind_scale_factor=5)
                for _ in range(min(self.num_vtols_to_render, self.num_envs))
            ]            

            self.world_artists = None
            self.title_artist = self.ax.set_title('t = {}'.format(self.t))
            self.bar_artists = None

            
            # NEW: Goal markers for visualization
            self.goal_markers = None
        
        # Default rotor speeds for hover (approximate)
        self.default_rotor_speed = torch.sqrt(
            self.vtol_params.mass * self.vtol_params.g / 
            (3 * self.vtol_params.k_eta_front)
        )
        
        self.reset_options = dict(reset_options)
        self.debug_states = np.zeros((min(self.num_envs, 5), int(self.max_time * self.sim_rate), 3))
        self.counts = np.zeros(min(self.num_envs, 5))
        self.cum_rewards = np.zeros(self.num_envs)

        # For saving training progress videos
        self.recording = False
        self.frames = []

    
    def close(self):
        pass
    
    def reset_idx(self, env_idx, options):
        """Reset the idx-th VTOL with goal position."""
        if options['initial_states'] == 'random':
            pos = torch.rand(3, device=self.device, dtype=torch.float64) * \
                  2 * options['pos_bound'] - options['pos_bound']
            vel = torch.rand(3, device=self.device, dtype=torch.float64) * \
                  2 * options['vel_bound'] - options['vel_bound']
            
            self.vehicle_states['x'][env_idx] = pos.double()
            self.vehicle_states['v'][env_idx] = vel.double()
            self.vehicle_states['q'][env_idx] = torch.tensor([0, 0, 0, 1], device=self.device).double()
            self.vehicle_states['w'][env_idx] = torch.zeros(3, device=self.device).double()
            self.vehicle_states['wind'][env_idx] = torch.zeros(3, device=self.device).double()
            self.vehicle_states['rotor_speeds'][env_idx] = torch.ones(3, device=self.device).double() * \
                                                           self.default_rotor_speed[env_idx]
            self.vehicle_states['rotor_angles'][env_idx] = torch.zeros(2, device=self.device).double()
            
            # NEW: Set random goal position far from start
            min_dist = options.get('min_goal_distance', 15.0)
            max_dist = options.get('max_goal_distance', 25.0)
            goal_height_range = options.get('goal_height_range', (-2, 2))



            
            # World center (RotorPy World.empty is centered at 0)
            world_center = torch.zeros(3, device=self.device, dtype=torch.float64)

            # Random direction in XY plane
            theta = 2 * torch.pi * torch.rand(1, device=self.device, dtype=torch.float64)
            direction_xy = torch.tensor(
                [torch.cos(theta), torch.sin(theta), 0.0],
                device=self.device,
                dtype=torch.float64
            ).squeeze()

            # Distance (fixed or range)
            distance = torch.rand(1, device=self.device, dtype=torch.float64) * \
                    (max_dist - min_dist) + min_dist

            # XY offset
            goal_offset = direction_xy * distance

            # Sample goal height (absolute, NOT relative)
            goal_z = torch.rand(1, device=self.device, dtype=torch.float64) * \
                    (goal_height_range[1] - goal_height_range[0]) + goal_height_range[0]

            # Final goal position
            self.goal_position[env_idx] = world_center + goal_offset
            self.goal_position[env_idx, 2] = goal_z


            # OLD goal spawn relative to drone start position
            # Generate random direction in 3D
            #direction = torch.randn(3, device=self.device, dtype=torch.float64)
            #direction = direction / torch.norm(direction)
            
            # Random distance between min and max
            #distance = torch.rand(1, device=self.device, dtype=torch.float64) * (max_dist - min_dist) + min_dist
            
            # Calculate goal offset from start position
            #goal_offset = direction * distance
            
            # Optional: constrain goal height to specific range
            #goal_offset[2] = torch.rand(1, device=self.device, dtype=torch.float64) * \
            #                (goal_height_range[1] - goal_height_range[0]) + goal_height_range[0]
            
            # Set goal position
            #self.goal_position[env_idx] = pos + goal_offset
            
            # Ensure goal is within world bounds (with margin)
            world_margin = 2.0
            for i, bound in enumerate([(0, 1), (2, 3), (4, 5)]):
                self.goal_position[env_idx, i] = torch.clamp(
                    self.goal_position[env_idx, i],
                    self.world.world['bounds']['extents'][bound[0]] + world_margin,
                    self.world.world['bounds']['extents'][bound[1]] - world_margin
                )
            
            # Store initial distance for progress tracking
            self.prev_dist_to_goal[env_idx] = torch.norm(
                self.vehicle_states['x'][env_idx] - self.goal_position[env_idx]
            )

        elif options['initial_states'] == 'deterministic':
            for key in self.initial_states.keys():
                self.vehicle_states[key][env_idx] = self.initial_states[key][env_idx]
            
            # Set a default goal for deterministic reset
            self.goal_position[env_idx] = torch.tensor([20.0, 0.0, 0.0], device=self.device).double()
            self.prev_dist_to_goal[env_idx] = torch.norm(
                self.vehicle_states['x'][env_idx] - self.goal_position[env_idx]
            )
        
        elif isinstance(options['initial_states'], dict):
            assert all(key in options['initial_states'] for key in 
                      ('x', 'v', 'q', 'w', 'wind', 'rotor_speeds', 'rotor_angles'))
            for key in options['initial_states'].keys():
                self.vehicle_states[key][env_idx] = options['initial_states'][key][env_idx].double().to(self.device)
            
            # Set a default goal for custom initial states
            self.goal_position[env_idx] = torch.tensor([20.0, 0.0, 0.0], device=self.device).double()
            self.prev_dist_to_goal[env_idx] = torch.norm(
                self.vehicle_states['x'][env_idx] - self.goal_position[env_idx]
            )
        else:
            raise ValueError("Invalid initial_states option")
        
        self.t[env_idx] = 0.0
        self.reward[env_idx] = 0.0
        self.cum_rewards[env_idx] = 0.0
        
        if options["params"] == "random" and options.get("randomization_ranges"):
            # Implement VTOL-specific randomization if needed
            pass
    
    def reset(self, seed=None, options=None):
        """Reset all environments."""
        if options is None:
            options = self.reset_options
        
        if 'pos_bound' not in options:
            options['pos_bound'] = 2
        if 'vel_bound' not in options:
            options['vel_bound'] = 0
        if 'initial_states' not in options:
            options['initial_states'] = 'random'
        if 'min_goal_distance' not in options:
            options['min_goal_distance'] = 15.0
        if 'max_goal_distance' not in options:
            options['max_goal_distance'] = 25.0
        if 'goal_height_range' not in options:
            options['goal_height_range'] = (-2, 2)
        
        assert options['pos_bound'] >= 0 and options['vel_bound'] >= 0
        
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
        
        for i in range(self.num_envs):
            self.reset_idx(i, options)
        

        self.t = np.zeros(self.num_envs)
        self.reward = np.zeros(self.num_envs)
        
        observation = self._get_obs()
        self.reset_infos = {}
        self.render()
        
        # DEBUG
        print("Initial positions (first 8):", self.vehicle_states['x'][:8].cpu().numpy())
        print("Goal positions (first 8):", self.goal_position[:8].cpu().numpy())
        print("Initial distances to goal (first 8):", self.prev_dist_to_goal[:8].cpu().numpy())
        print("World extents:", self.world.world['bounds']['extents'])
        
        return observation
    
    def step(self, action):
        """Step all environments forward."""
        # Rescale action and create control dict
        self.control_dict = self.rescale_action(action)

        for key in self.control_dict.keys():
            self.control_dict[key] = torch.from_numpy(self.control_dict[key]).to(self.device).double()
        
        # Update wind
        self.vehicle_states['wind'] = self.wind_profile.update(self.t, self.vehicle_states['x'])
        
        # Step dynamics
        self.vehicle_states = self.vtols.step(self.vehicle_states, self.control_dict, self.t_step)
        pre_termination_obs = self._get_obs()
        
        # Update time
        self.t += self.t_step
        
        # Check termination conditions
        oob = self._is_out_of_bounds()
        time_done = self.t >= self.max_time
        
        # NEW: Check if goal is reached
        dist_to_goal = torch.norm(self.vehicle_states['x'] - self.goal_position, dim=-1)
        goal_reached = (dist_to_goal < 1.0).cpu().numpy()
        
        dones = np.logical_or(oob, time_done)
        dones = np.logical_or(dones, goal_reached)

        # Compute rewards (now passes goal position)
        self.reward = self._get_reward(pre_termination_obs, action)
        self.cum_rewards += self.reward
        
        # Handle resets
        infos = [{} for _ in range(self.num_envs)]
        for env_idx in range(self.num_envs):
            if goal_reached[env_idx]:
                infos[env_idx]["terminal_observation"] = pre_termination_obs[env_idx]
                infos[env_idx]["TimeLimit.truncated"] = False
                infos[env_idx]["goal_reached"] = True
                infos[env_idx]["success"] = True
                print(f"Environment {env_idx} reached goal! Cumulative reward: {self.cum_rewards[env_idx]:.2f}")
                self.reset_idx(env_idx, self.reset_options)
            elif time_done[env_idx]:
                infos[env_idx]["terminal_observation"] = pre_termination_obs[env_idx]
                infos[env_idx]["TimeLimit.truncated"] = True
                infos[env_idx]["goal_reached"] = False
                self.reset_idx(env_idx, self.reset_options)
            elif oob[env_idx]:
                infos[env_idx]["terminal_observation"] = pre_termination_obs[env_idx]
                infos[env_idx]["TimeLimit.truncated"] = False
                infos[env_idx]["goal_reached"] = False
                self.reset_idx(env_idx, self.reset_options)
        
        self.render()
        observation = self._get_obs()
        
        return (observation, self.reward, dones, infos)
    
    def rescale_action(self, action):
        """Rescale normalized actions to physical units."""
        control_dict = {}
        
        if self.control_mode == 'cmd_motor_speeds_and_tilts':
            control_dict['cmd_motor_speeds'] = _minmax_scale(action[:, 0:3], self.rotor_speed_min, self.rotor_speed_max)
            control_dict['cmd_rotor_angles'] = _minmax_scale(action[:, 3:], self.servo_min, self.servo_max)

        elif self.control_mode == 'cmd_motor_thrusts_and_tilts':
            thrusts = np.zeros((self.num_envs, 3))
            thrusts[:, 0] = _minmax_scale(action[:, 0], self.min_thrust_front, self.max_thrust_front).flatten()
            thrusts[:, 1] = _minmax_scale(action[:, 1], self.min_thrust_rear, self.max_thrust_rear).flatten()
            thrusts[:, 2] = _minmax_scale(action[:, 2], self.min_thrust_rear, self.max_thrust_rear).flatten()
            
            tilts = np.zeros((self.num_envs, 2))
            tilts[:, 0] = _minmax_scale(action[:, 3], self.servo_min, self.servo_max).flatten()
            tilts[:, 1] = _minmax_scale(action[:, 4], self.servo_min, self.servo_max).flatten()
            
            control_dict['cmd_motor_thrusts'] = thrusts
            control_dict['cmd_rotor_angles'] = tilts
        
        return control_dict
    
    def _get_reward(self, observation, action):
        """Compute reward with goal position and progress tracking."""
        # Extract current distance
        current_pos = self.vehicle_states['x']
        current_dist = torch.norm(current_pos - self.goal_position, dim=-1)
        
        # Call reward function with goal and previous distance
        reward = self.reward_fn(
            observation, 
            action,
            goal_position=self.goal_position.cpu().numpy(),
            prev_dist=self.prev_dist_to_goal.cpu().numpy()
        )
#        # If using vec_navigation_reward
#        reward = self.reward_fn(
#            observation, 
#            action,
#            goal_position=self.goal_position.cpu().numpy(),
#        )        
        
        # Update prev_dist for next step
        self.prev_dist_to_goal = current_dist.detach().clone()
        
        return reward
    
    def _is_out_of_bounds(self):
        """Check if any VTOL is out of bounds."""
        se = torch.any(torch.abs(self.vehicle_states['v']) > 100, dim=-1)
        se = torch.logical_or(se, torch.any(torch.abs(self.vehicle_states['w']) > 100, dim=-1))
        
        # Check world bounds
        for i, bound in enumerate([(0, 1), (2, 3), (4, 5)]):
            se = torch.logical_or(se,
                torch.logical_or(
                    self.vehicle_states['x'][:, i] < self.world.world['bounds']['extents'][bound[0]],
                    self.vehicle_states['x'][:, i] > self.world.world['bounds']['extents'][bound[1]]
                ))
        
        return se.cpu().numpy()

    def _get_obs(self):
        """Get observation: [x, v, q, w, rotor_angles, goal]."""
        state_vec = torch.cat([
            self.vehicle_states['x'],
            self.vehicle_states['v'],
            self.vehicle_states['q'],
            self.vehicle_states['w'],
            self.vehicle_states['rotor_angles'],
            self.goal_position  # NEW: Include goal in observation
        ], dim=-1)
        return state_vec.float().cpu().numpy()
    
    def seed(self, seed=None):
        np.random.seed(seed)
        torch.manual_seed(seed)
    
    def render(self, mode=None):
        if self.render_mode[0] == '3D':
            for env_idx in range(min(self.num_envs, self.num_vtols_to_render)):
                self._plot_vtol(env_idx)
        elif self.render_mode[0] == 'console':
            for env_idx in range(min(self.num_envs, 10)):
                self._print_vtol(env_idx)
    
    def _print_vtol(self, env_idx):
        dist_to_goal = np.linalg.norm(
            self.vehicle_states['x'][env_idx].cpu().numpy() - 
            self.goal_position[env_idx].cpu().numpy()
        )
        print(f"env_idx: {env_idx} Time: {self.t[env_idx]:.2f} \t "
              f"Position: ({self.vehicle_states['x'][env_idx][0]:.2f}, "
              f"{self.vehicle_states['x'][env_idx][1]:.2f}, "
              f"{self.vehicle_states['x'][env_idx][2]:.2f}) \t "
              f"Distance to goal: {dist_to_goal:.2f} \t "
              f"Reward: {self.reward[env_idx]:.2f}")

    def start_recording(self, filename="episode.gif"):
        self.recording = True
        self.frames = []
        self.record_file = filename

    def stop_recording(self):
        if self.recording and len(self.frames) > 0:
            print('Render fps:', self.render_fps)
            imageio.mimsave(self.record_file, self.frames, fps=self.render_fps)
            print(f'Saved recording to {self.record_file}')
        self.recording = False
        self.frames = []

    def _plot_vtol(self, env_idx):
        if abs(self.t[env_idx] / (1 / self.metadata['render_fps']) - 
               round(self.t[env_idx] / (1 / self.metadata['render_fps']))) > 5e-2:
            return
        
        plot_position = deepcopy(self.vehicle_states['x'][env_idx].cpu().numpy())
        plot_rotation = Rotation.from_quat(self.vehicle_states['q'][env_idx].cpu().numpy()).as_matrix()
        plot_wind = deepcopy(self.vehicle_states['wind'][env_idx].cpu().numpy())
        plot_rotor_angles = deepcopy(self.vehicle_states['rotor_angles'][env_idx].cpu().numpy())
        
        if self.world_artists is None and not ('x' in self.ax.get_xlabel()):
            self.world_artists = self.world.draw(self.ax)
            self.ax.plot(0, 0, 0, 'go', markersize=8, label='Origin')
        
        # NEW: Plot goal markers
        goal_pos = self.goal_position[env_idx].cpu().numpy()
        if self.goal_markers is None:
            self.goal_markers = []
            for i in range(min(self.num_vtols_to_render, self.num_envs)):
                marker = self.ax.plot([goal_pos[0]], [goal_pos[1]], [goal_pos[2]], 
                                     'r*', markersize=10, label='Goal' if i == 0 else '')[0]
                self.goal_markers.append(marker)
              #  # Add a sphere around the goal to show the "reached" threshold
              #  u = np.linspace(0, 2 * np.pi, 20)
              #  v = np.linspace(0, np.pi, 20)
              #  x_sphere = 1.0 * np.outer(np.cos(u), np.sin(v)) + goal_pos[0]
              #  y_sphere = 1.0 * np.outer(np.sin(u), np.sin(v)) + goal_pos[1]
              #  z_sphere = 1.0 * np.outer(np.ones(np.size(u)), np.cos(v)) + goal_pos[2]
              #  self.ax.plot_surface(x_sphere, y_sphere, z_sphere, alpha=0.1, color='red')
        else:
            self.goal_markers[env_idx].set_data([goal_pos[0]], [goal_pos[1]])
            self.goal_markers[env_idx].set_3d_properties([goal_pos[2]])
        
        # Draw VTOL
        self.vtol_objs[env_idx].transform(position=plot_position, rotation=plot_rotation, 
                                          wind=plot_wind, rotor_angles=plot_rotor_angles)
        
        # Update title with distance to goal
        dist_to_goal = np.linalg.norm(plot_position - goal_pos)
        self.title_artist.set_text(f't = {self.t[env_idx]:.2f}s | Distance to goal: {dist_to_goal:.2f}m')
        
        # Add legend on first render
        if not hasattr(self, '_legend_added'):
            self.ax.legend()
            self._legend_added = True
        
        plt.pause(1e-9)

        # Record frame for GIF
        if self.recording:
            self.fig.canvas.draw()
            frame = np.array(self.fig.canvas.renderer.buffer_rgba())
            self.frames.append(frame)

    # Stable Baselines3 compatibility methods
    def set_attr(self, attr_name, value, indices=None):
        pass
    
    def get_attr(self, attr_name, indices=None):
        return getattr(self, attr_name)
    
    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in range(self.num_envs)]
    
    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        pass
    
    def step_async(self, actions):
        self.async_action = actions
    
    def step_wait(self):
        results = self.step(self.async_action)
        self.async_action = None
        return results


def make_default_vtol_env(num_envs, vtol_params, control_mode, device, **kwargs):
    """
    Helper function to create a default VTOL environment.
    
    Parameters:
        num_envs: Number of parallel environments
        vtol_params: VTOL parameter dict
        control_mode: Control mode string
        device: torch device
        **kwargs: Additional arguments passed to VTOLEnv
    """
    # Default initial state: hover configuration
    #hover_rotor_speed = np.sqrt(vtol_params['mass'] * 9.81 / 
    #                            (3 * vtol_params['k_eta_front']))  # Approximate
    
    hover_rotor_speed  = 1200.0
    x0 = {
        'x': torch.zeros(num_envs, 3, device=device).double(),
        'v': torch.zeros(num_envs, 3, device=device).double(),
        'q': torch.tensor([0, 0, 0, 1], device=device).repeat(num_envs, 1).double(),
        'w': torch.zeros(num_envs, 3, device=device).double(),
        'wind': torch.zeros(num_envs, 3, device=device).double(),
        'rotor_speeds': torch.tensor([hover_rotor_speed, hover_rotor_speed, hover_rotor_speed], 
                                     device=device).repeat(num_envs, 1).double(),
        #'rotor_angles': torch.tensor([np.pi/2, np.pi/2], device=device).repeat(num_envs, 1).double()  # Vertical (hover)
        'rotor_angles': torch.tensor([0, 0], device=device).repeat(num_envs, 1).double()  # Vertical (hover)        
    }

    # Alternative initial state: forward flight
    x1 = {
        'x': torch.zeros(num_envs, 3, device=device).double(),
        'v': torch.zeros(num_envs, 3, device=device).double(),    
        'q': torch.tensor([0, 0, 0, 1], device=device).repeat(num_envs, 1).double(),
        'w': torch.zeros(num_envs, 3, device=device).double(),
        'wind': torch.zeros(num_envs, 3, device=device).double(),
        'rotor_speeds': torch.tensor([300.0, hover_rotor_speed, hover_rotor_speed], 
                                     device=device).repeat(num_envs, 1).double(),
        'rotor_angles': torch.tensor([np.pi/2, np.pi/2], device=device).repeat(num_envs, 1).double()  # Horisontal (Foward flight)
        
    }    
    
    return VTOLEnv(
        num_envs,
        #initial_states=x0,
        initial_states=x0,        
        vtol_params=vtol_params,
        #max_time=5,
        control_mode=control_mode,
        device=device,
        **kwargs
    )