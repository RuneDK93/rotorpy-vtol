'''
Template taining script for the 3 rotor VTOL vehicle to learn to navigate from A to B. 
This script is NOT well-tested. Check out the hover vesion instead, which is more stable and has been used for training.
The vehicle is controlled using the cmd_motor_speeds_and_tilts control abstraction, which means that the actions are the speeds of the 3 rotors and the tilt angles of the 2 rear rotors.
'''
import os
from datetime import datetime
import torch


from rotorpy.vehicles.vtol_params import vtol_params
from rotorpy.learning.vtol_environments import VTOLEnv, make_default_vtol_env  # Helper script for generating the environment

from rotorpy.learning.vtol_environments_nav import VTOLEnv, make_default_vtol_env  #  navigation environment
from rotorpy.learning.learning_utils import *
from rotorpy.learning.vtol_reward_functions import vec_progressive_navigation_reward




models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rotorpy", "learning", "policies")
log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rotorpy", "learning", "logs")
if not os.path.exists(models_dir):
    os.makedirs(models_dir)
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

# Next import Stable Baselines.
try:
    import stable_baselines3
except:
    raise ImportError('To run this example you must have Stable Baselines installed. Try installing rotorpy with pip install rotorpy.[learning]')

from stable_baselines3 import PPO                                   # PPO for training.
from stable_baselines3.ppo.policies import MlpPolicy                #  polic represented by MLP
from stable_baselines3.common.vec_env import VecMonitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList, BaseCallback


# Class for recording gifs during training
class GifCallback(BaseCallback):
    def __init__(self, eval_env, save_every=1e6, verbose=0):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.save_every = save_every
    print('GifCallback initialized')

    def _on_step(self):
        if self.num_timesteps % self.save_every == 0:
            env = self.eval_env  # no .envs, just use the eval_env directly
            env.start_recording(f"drone_{self.num_timesteps}.gif")
            print('GifCallback recording started')
            obs = self.eval_env.reset()
            done = np.array([False])  # dummy initial

            while not done[0]:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                env.render()
            env.stop_recording()
        return True


# The control abstraction.
control_mode = "cmd_motor_speeds_and_tilts" 

# We will use 512 parallel environments 
num_envs = 512

device = torch.device("cpu")

max_time = 15
# LARGER WORLD for navigation
world_size = 50  # ±30m in each axis (was ±8m)
from rotorpy.world import World
navigation_world = World.empty(
    (-world_size, world_size, -world_size, world_size, -world_size, world_size)
)
# Navigation-specific reset options
nav_reset_options = {
        "params": "random",
        "initial_states": "random",
        "vel_bound": 0.5,  # Small initial velocity
        "pos_bound": 5,    # Can start anywhere in ±5m box
        "min_goal_distance": 40.0,  # Goals are 20-30m away
        "max_goal_distance": 45.0,
        "goal_height_range": (0, 1.0),  # Goals can be at different heights
    }

# Generate random vehicle params for the drones.
random_vtol_params = generate_random_vtol_vehicle_params(num_envs, device, vtol_params, vtol_randomizations)



# Setup environment based on navigation 
env = make_default_vtol_env(num_envs,
                            random_vtol_params,
                            control_mode,
                            device,
                            render_mode="None",
                            reward_fn=vec_progressive_navigation_reward,
                            aero=True,
                            max_time=max_time,  # Longer episodes for navigation (was 5)    
                            world=navigation_world,
                            reset_options=nav_reset_options,
                            )
    # Apply reset options
for key, value in nav_reset_options.items():
    env.reset_options[key] = value



wrapped_env = VecMonitor(env)

start_time = datetime.now()

num_eval_envs = 10


eval_env = VecMonitor(make_default_vtol_env(10, vtol_params, control_mode, device, render_mode="3D",
                                                 reward_fn=vec_progressive_navigation_reward,
                                                 max_time=max_time,  # Longer episodes for navigation (was 5)  
                                                 world=navigation_world,
                                                 reset_options=nav_reset_options)) # no wind



checkpoint_callback = CheckpointCallback(save_freq=max(50000//num_envs, 1), save_path=f"{models_dir}/PPO/hover_{control_mode}_{start_time.strftime('%b-%d_%H-%M')}/",
                                         name_prefix='hover')


eval_callback = EvalCallback(eval_env, eval_freq=1e6//num_envs, deterministic=True, render=False)
model = PPO(MlpPolicy,
            wrapped_env,
            n_steps=32,
            batch_size=1024,
            verbose=1,
            device=device,
            tensorboard_log=log_dir)


# Save training
gif_callback = GifCallback(eval_env, save_every=1e6//num_envs)

num_timesteps = 20e6 # 10e6
model.learn(total_timesteps=num_timesteps, reset_num_timesteps=False,
            tb_log_name="PPO-QuadVec_"+control_mode+"_"+ start_time.strftime('%b-%d-%H-%M'),
            callback=CallbackList([checkpoint_callback, eval_callback,gif_callback]))