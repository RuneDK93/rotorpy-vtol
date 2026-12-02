'''
Training script for the 3 rotor VTOL vehicle. 
Will be trained to hover at the origin in the presence of wind. The vehicle is controlled using the
cmd_motor_speeds_and_tilts control abstraction, which means that the actions are the speeds of the 3 rotors and the tilt angles of the 2 rear rotors.
'''

# Add the project root to Pythons module search path
import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


import os
from datetime import datetime
import torch

from rotorpy.vehicles.vtol_params import vtol_params
from rotorpy.learning.vtol_environments import VTOLEnv, make_default_vtol_env  # Helper script for generating the environment
from rotorpy.learning.quadrotor_reward_functions import vec_hover_reward
from rotorpy.learning.learning_utils import * 

from rotorpy.wind.default_winds import NoWind, ConstantWind, SinusoidWind, LadderWind, BatchedConstantWind, BatchedSinusoidWind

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


# The control abstraction we will use
control_mode = "cmd_motor_speeds_and_tilts" 

# We will use 512 parallel environments 
num_envs = 512

device = torch.device("cpu")

# Generate random vehicle params for the drones.
random_vtol_params = generate_random_vtol_vehicle_params(num_envs, device, vtol_params, vtol_randomizations)


# Sinusoid wind
amplitudes = torch.tensor([3.0, 3.0, 0.5], device=device).repeat(num_envs, 1)
frequencies = torch.tensor([0.1, 0.07, 0.2], device=device).repeat(num_envs, 1)
#amplitudes = torch.tensor([15.0, 10.0, 2.5], device=device).repeat(num_envs, 1)
#frequencies = torch.tensor([0.1/5, 0.07/5, 0.2/5], device=device).repeat(num_envs, 1)
phases = torch.rand(num_envs, 3, device=device) * 10.0
wind_profile = BatchedSinusoidWind(
    amplitudes=amplitudes,
    frequencies=frequencies,
    phases=phases
)

env = make_default_vtol_env(num_envs,
                           random_vtol_params,
                           control_mode,
                           device,
                           render_mode="None",
                           reward_fn=vec_hover_reward,
                           aero=True,#)
                           wind_profile=wind_profile
                           )


env.reset_options["params"] = "random"
env.reset_options["vel_bound"] = 1 # was 0.5 m/s for small drone
env.reset_options["pos_boud"] = 4 # was 2 m for small drone
wrapped_env = VecMonitor(env)

start_time = datetime.now()


# Eval environment for recording gifs during training
num_eval_envs = 10
amplitudes = torch.tensor([3.0, 3.0, 0.5], device=device).repeat(num_eval_envs, 1)
frequencies = torch.tensor([0.1, 0.07, 0.2], device=device).repeat(num_eval_envs, 1)
#amplitudes = torch.tensor([15.0, 10.0, 2.5], device=device).repeat(num_eval_envs, 1)
#frequencies = torch.tensor([0.1/5, 0.07/5, 0.2/5], device=device).repeat(num_eval_envs, 1)
phases = torch.rand(num_eval_envs, 3, device=device) * 10.0
wind_profile = BatchedSinusoidWind(
    amplitudes=amplitudes,
    frequencies=frequencies,
    phases=phases
)
eval_env = VecMonitor(make_default_vtol_env(10, vtol_params, control_mode, device, render_mode="3D", reward_fn=vec_hover_reward,wind_profile=wind_profile))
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