"""
VTOL Environment for Reinforcement Learning.
Adapted from QuadrotorEnv for 3-rotor VTOL with tiltable rear rotors.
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
#from rotorpy.utils.shapes import Quadrotor, VTOLVisual, VTOLVisualLinesTilt # visualization
from rotorpy.utils.shapes import VTOLVisualLinesTilt # visualization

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
    'randomization_ranges': {}  # VTOL-specific randomization ranges
}


def _minmax_scale(x, min_values, max_values):
    """Scale array from [-1, 1] to [min_values, max_values]."""
    x_scaled = np.clip((x+1)/2 * (max_values - min_values) + min_values, min_values, max_values)
    return x_scaled


class VTOLEnv(VecEnv):
    """
    VTOL environment for reinforcement learning.
    
    Features:
    - 3 rotors (1 fixed front, 2 tiltable rear)
    - Control modes: 'cmd_motor_speeds_and_tilts', 'cmd_motor_thrusts_and_tilts'
    - Supports batched parallel simulation for efficient RL training
    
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

        #self.metadata["render_fps"] = render_fps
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
        
        # Observation space: [x(3), v(3), q(4), w(3), rotor_angles(2)] = 15
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32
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
            wbound = 8 # world bound size in meters. I.e +- this value in each axis. Ensure larger drones actually fit within the bounds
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
#                VTOLVisualLinesTilt(self.ax, wind=True, color=np.random.choice(colors), wind_scale_factor=5)
                VTOLVisualLinesTilt(self.ax, wind=True, color='lightsteelblue')

                for _ in range(min(self.num_vtols_to_render, self.num_envs))
            ]            

            self.world_artists = None
            self.title_artist = self.ax.set_title('t = {}'.format(self.t))
            self.bar_artists = None

        
        # Default rotor speeds for hover (approximate)
        self.default_rotor_speed = torch.sqrt(
            self.vtol_params.mass * self.vtol_params.g / 
            (3 * self.vtol_params.k_eta_front)  # Approximate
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
        """Reset the idx-th VTOL."""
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
            self.vehicle_states['rotor_angles'][env_idx] = torch.zeros(2, device=self.device).double()  # Hover mode   

            # DEBUG: Manually configure initial states for visualization testing. Does right / left 
            #self.vehicle_states['rotor_angles'][env_idx][0] =  torch.tensor(np.degrees(90), device=self.device)  # Hover mode   
            #self.vehicle_states['rotor_speeds'][env_idx][1] =  torch.tensor(0, device=self.device)  # Hover mode   


            # FOR FORWARD FLIGHT INITIALIZATION
#            self.vehicle_states['rotor_speeds'][env_idx] = torch.tensor(
#                [300.0, self.default_rotor_speed[env_idx], self.default_rotor_speed[env_idx]],
#                device=self.device,
#                dtype=torch.double)
#            self.vehicle_states['rotor_angles'][env_idx] = torch.ones(2, device=self.device).double() * np.pi/2  
        


        elif options['initial_states'] == 'deterministic':
            for key in self.initial_states.keys():
                self.vehicle_states[key][env_idx] = self.initial_states[key][env_idx]
        
        elif isinstance(options['initial_states'], dict):
            assert all(key in options['initial_states'] for key in 
                      ('x', 'v', 'q', 'w', 'wind', 'rotor_speeds', 'rotor_angles'))
            for key in options['initial_states'].keys():
                self.vehicle_states[key][env_idx] = options['initial_states'][key][env_idx].double().to(self.device)
        else:
            raise ValueError("Invalid initial_states option")
        
        self.t[env_idx] = 0.0
        self.reward[env_idx] = 0.0
        self.cum_rewards[env_idx] = 0.0
        
        if options["params"] == "random" and options.get("randomization_ranges"):
            # Implement VTOL-specific randomization if needed
            pass
    
    def reset(self, seed=None, options=None):

        # DEBUG
        # At the start of training optionally print the initial states for the first few envs
       # print("initial positions (first 8):", self.vehicle_states['x'][:8].cpu().numpy())
       # print("initial velocities (first 8):", self.vehicle_states['v'][:8].cpu().numpy())
       # print("world extents:", self.world.world['bounds']['extents'])


        """Reset all environments."""
        if options is None:
            options = self.reset_options
        
        if 'pos_bound' not in options:
            options['pos_bound'] = 2
        if 'vel_bound' not in options:
            options['vel_bound'] = 0
        if 'initial_states' not in options:
            options['initial_states'] = 'random'
        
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

        dones = np.logical_or(oob, time_done)

        # Compute rewards
        self.reward = self._get_reward(pre_termination_obs, action)
        self.cum_rewards += self.reward
        
        # Handle resets
        infos = [{} for _ in range(self.num_envs)]
        for env_idx in range(self.num_envs):
            if time_done[env_idx]:
                infos[env_idx]["terminal_observation"] = pre_termination_obs[env_idx]
                infos[env_idx]["TimeLimit.truncated"] = True
                self.reset_idx(env_idx, self.reset_options)
            elif oob[env_idx]:
                infos[env_idx]["terminal_observation"] = pre_termination_obs[env_idx]
                infos[env_idx]["TimeLimit.truncated"] = False
                self.reset_idx(env_idx, self.reset_options)
        
        self.render()
        observation = self._get_obs()
        
        return (observation, self.reward, dones, infos)
    
    def rescale_action(self, action):
        """Rescale normalized actions to physical units."""
        control_dict = {}
        

        if self.control_mode == 'cmd_motor_speeds_and_tilts':
            # Scale the action to min and max motor speeds.
            control_dict['cmd_motor_speeds'] = _minmax_scale(action[:, 0:3], self.rotor_speed_min, self.rotor_speed_max)
            control_dict['cmd_rotor_angles'] = _minmax_scale(action[:, 3:], self.servo_min, self.servo_max)



        # OBS: Not tested yet
        elif self.control_mode == 'cmd_motor_thrusts_and_tilts':
            # action: [front_thrust, right_thrust, left_thrust, right_tilt, left_tilt]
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
        return self.reward_fn(observation, action)
    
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
        """Get observation: [x, v, q, w, rotor_angles]."""
        state_vec = torch.cat([
            self.vehicle_states['x'],
            self.vehicle_states['v'],
            self.vehicle_states['q'],
            self.vehicle_states['w'],
            self.vehicle_states['rotor_angles']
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
        print(f"env_idx: {env_idx} Time: {self.t[env_idx]:.2f} \t "
            f"Position: ({self.vehicle_states['x'][env_idx][0]:.2f}, "
            f"{self.vehicle_states['x'][env_idx][1]:.2f}, "
            f"{self.vehicle_states['x'][env_idx][2]:.2f}) \t "
            f"Reward: {self.reward[env_idx]:.2f}")

    def start_recording(self, filename="episode.gif"):
        self.recording = True
        self.frames = []
        self.record_file = filename

    def stop_recording(self):
        if self.recording and len(self.frames) > 0:
            print('render fps', self.render_fps)

            # Fixing crash bug when frames are not the same size
            base_shape = self.frames[0].shape
            self.frames = [f for f in self.frames if f.shape == base_shape]     
            #
            imageio.mimsave(self.record_file, self.frames, fps=self.render_fps)            
            self.recording = False
            self.frames = []

    def _create_status_bars(self):
        """Create the visualization bars for rotor speeds and tilt angles"""
        # Create a secondary axis for the status bars on the right side
        # Position: [left, bottom, width, height]
        self.status_ax = self.fig.add_axes([0.82, 0.15, 0.15, 0.7])
        self.status_ax.set_xlim(0, 1)
        self.status_ax.set_ylim(0, 5.5)
        self.status_ax.axis('off')
        
        # Initialize bar containers
        bar_left = 0.1
        bar_width = 0.8
        bar_height = 0.6        
        bar_center_x = bar_left + bar_width / 2

        
        # Positions for each bar (from top to bottom)
        positions = {
            'front_rotor': 5.0,
            'right_rotor': 4.0,
            'left_rotor': 3.0,
            'right_tilt': 1.5,
            'left_tilt': 0.5   
        }
        
        bars = {}
        labels = {}
        value_texts = {}
        
        # Create rotor speed bars
        for name, y_pos in [('front_rotor', positions['front_rotor']), 
                            ('right_rotor', positions['right_rotor']),
                            ('left_rotor', positions['left_rotor'])]:
            # Background bar (gray)
            self.status_ax.barh(y_pos, bar_width, bar_height, left=0.1, 
                            color='lightgray', edgecolor='black', linewidth=1)
            # Foreground bar (will be colored based on value)
            bars[name] = self.status_ax.barh(y_pos, 0, bar_height, left=0.1, 
                                            color='green', edgecolor='black', linewidth=1)[0]
            # Label
            label_name = name.replace('_', ' ').title()

            labels[name] = self.status_ax.text(
                bar_left,
                #y_pos + bar_height / 2 + 0.35,   
                y_pos + bar_height / 2 + 0.05,   # space above bar              
                label_name,
                ha='left',
                va='bottom',
                fontsize=8,
                fontweight='bold'
            )


            value_texts[name] = self.status_ax.text(
                bar_center_x,
                y_pos,
                '0%',
                ha='center',
                va='center',
                fontsize=7,
                fontweight='bold'
            )

        # Create tilt angle bars
        for name, y_pos in [('right_tilt', positions['right_tilt']),
                            ('left_tilt', positions['left_tilt'])]:
            # Background bar (gray)
            self.status_ax.barh(y_pos, bar_width, bar_height, left=0.1, 
                            color='lightgray', edgecolor='black', linewidth=1)
            # Foreground bar (will be colored based on value)
            bars[name] = self.status_ax.barh(y_pos, 0, bar_height, left=0.1, 
                                            color='blue', edgecolor='black', linewidth=1)[0]
            # Label
            label_name = name.replace('_', ' ').title()
            labels[name] = self.status_ax.text(
                bar_left,
                y_pos + bar_height / 2 + 0.05, # space above bar
                label_name,
                ha='left',
                va='bottom',
                fontsize=8,
                fontweight='bold'
            )

            value_texts[name] = self.status_ax.text(
                bar_center_x,
                y_pos,
                '0%',
                ha='center',
                va='center',
                fontsize=7,
                fontweight='bold'
            )
        return {'bars': bars, 'labels': labels, 'value_texts': value_texts}

    def _update_status_bars(self, env_idx):
        """Update the status bars with current rotor speeds and tilt angles"""
        if self.bar_artists is None:
            self.bar_artists = self._create_status_bars()
        
        # Get current values
        rotor_speeds = self.vehicle_states['rotor_speeds'][env_idx].cpu().numpy()  # [front, right, left]
        rotor_angles = self.vehicle_states['rotor_angles'][env_idx].cpu().numpy()  # [right, left]
    
        # Calculate percentages for rotor speeds
        rotor_speed_range = self.rotor_speed_max[env_idx] - self.rotor_speed_min[env_idx]
        rotor_percentages = (rotor_speeds - self.rotor_speed_min[env_idx]) / rotor_speed_range


        rotor_percentages = np.clip(rotor_percentages, 0, 1)  # Ensure 0-1 range
        
        # Calculate percentages for tilt angles
        tilt_min = self.servo_min[env_idx]
        tilt_range = self.servo_max[env_idx] - self.servo_min[env_idx]
        tilt_percentages = (rotor_angles - self.servo_min[env_idx]) / tilt_range
        tilt_percentages = np.clip(tilt_percentages, 0, 1)  # Ensure 0-1 range

        # Color mapping function (green -> yellow -> red)
        def get_color(percentage):
            # Ensure percentage is a scalar
            p = float(percentage)

            if p < 0.5:
                # Green to yellow
                return (2 * p, 1.0, 0.0)
            else:
                # Yellow to red
                return (1.0, 2 * (1 - p), 0.0)
        
        # Update rotor speed bars
#        rotor_names = ['front_rotor', 'right_rotor', 'left_rotor']
        # There is a visualization coordination issue here, left and right where swapped in visualization as compared to drone coordinate system.
        rotor_names = ['front_rotor', 'left_rotor', 'right_rotor'] # Swapped to match visualized layout, right / left rotors as viewed from behind the drone (pilot's view)

        for i, name in enumerate(rotor_names):
            percentage = float(rotor_percentages[i])
            bar_width = percentage * 0.8  # 0.8 is the max bar width
            self.bar_artists['bars'][name].set_width(bar_width)
            self.bar_artists['bars'][name].set_color(get_color(percentage))
            self.bar_artists['value_texts'][name].set_text(f'{percentage*100:.0f}%')
        
        # Update tilt angle bars
       # tilt_names = ['right_tilt', 'left_tilt'] 
        tilt_names = ['left_tilt', 'right_tilt'] # Swapped to match physical layout, right / left rotors as viewed from behind the drone (pilot's view)
        for i, name in enumerate(tilt_names):
            percentage = float(tilt_percentages[i])
            bar_width = percentage * 0.8  # 0.8 is the max bar width
            self.bar_artists['bars'][name].set_width(bar_width)
            self.bar_artists['bars'][name].set_color(get_color(percentage))
            # Convert percentage → radians → degrees
            angle_rad = tilt_min + percentage * tilt_range
            angle_deg = np.degrees(angle_rad)

            # Display real angle 
            self.bar_artists['value_texts'][name].set_text(f'{angle_deg[0]:.0f}°')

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
            self.ax.plot(0, 0, 0, 'go')
        
        self.vtol_objs[env_idx].transform(position=plot_position, rotation=plot_rotation, 
                                        wind=plot_wind, rotor_angles=plot_rotor_angles)
        
        # Update status bars
        self._update_status_bars(env_idx)
        
        self.title_artist.set_text(f't = {self.t[env_idx]:.2f}')
        plt.pause(1e-9)
        
        # Record frame
        if self.recording:
            # Convert canvas to RGB array
            self.fig.canvas.draw()

           # frame = np.array(self.fig.canvas.renderer.buffer_rgba())

            # Fixing crash bug when frames are not the same size
            # Get fixed-size RGB buffer
            w, h = self.fig.canvas.get_width_height()

            # non mac version
            #buf = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)
            #frame = buf.reshape((h, w, 3))

            # MacOS backend gives ARGB
            buf = np.frombuffer(self.fig.canvas.tostring_argb(), dtype=np.uint8)
            buf = buf.reshape((h, w, 4))
            # Convert ARGB → RGB
            frame = buf[:, :, 1:4]            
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
    
    hover_rotor_speed  = 2050 #1200.0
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
       # max_time=5,
        control_mode=control_mode,
        device=device,
        **kwargs
    )