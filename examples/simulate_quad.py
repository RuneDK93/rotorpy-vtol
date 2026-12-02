"""
Example usage of the QUAD class in RotorPy.
Demonstrates initialization, simulation steps, and plotting of results.

Coordinate System: RotorPy convention (z-up)
- x: forward, y: right, z: up (altitude)
- Gravity acts in -z direction
- Positive z velocity means climbing
"""


# Add the project root to Pythons module search path
import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


# code to run the standard rotorpy quadcopter
import numpy as np
import matplotlib.pyplot as plt

# There must also be a corresponding parameter file. 
from rotorpy.vehicles.multirotor import Multirotor
from rotorpy.vehicles.crazyflie_params import quad_params

print('Starting')

vtol = Multirotor(quad_params,enable_ground=True,aero=True) # Areodynamics are enabled, ground effect is enabled
# Simulation parameters
dt = 0.01  # time step, seconds
t_sim = 5.0  # total simulation time, seconds
n_steps = int(t_sim / dt)

# Data storage
time = np.zeros(n_steps)
position = np.zeros((n_steps, 3))
velocity = np.zeros((n_steps, 3))
attitude = np.zeros((n_steps, 4))  # quaternion
rotor_speeds = np.zeros((n_steps, 4))

# Initialize state
state = {'x': np.array([0,0,0]),
      'v': np.zeros(3,),
      'q': np.array([0, 0, 0, 1]), # [i,j,k,w]
      'w': np.zeros(3,),
      'wind': np.array([0,0,0]),  # Since wind is handled elsewhere, this value is overwritten
      'rotor_speeds': np.array([0, 0, 0, 0])}.copy()

# Simple simulation loop 
# First 3 seconds: high speed, then transition to low speed rotors
# with powerful updraft wind disturbance. Also add disturbance to one rotor to destabilize the quadcopter
# to inspect angles
for i in range(n_steps):
    t = i * dt
    time[i] = t
    # Define control based on time
    if t < 3.0:
        speed = 1900.0
        control = {
            'cmd_motor_speeds': np.array([speed,speed,speed,speed]),
        }
    else:
        speed =100.0
        control = {    
            'cmd_motor_speeds': np.array([speed,speed,speed,speed+10])} # # Add a bit of extra speed to one rotor to destabilize the quad                              
        state['wind'] = np.array([0.0, 0.0, 1000.0])
    # Store data
    position[i] = state['x']
    velocity[i] = state['v']
    attitude[i] = state['q']
    rotor_speeds[i] = state['rotor_speeds']
    # Step the simulation
    state = vtol.step(state, control, dt)
# Plotting
fig, axes = plt.subplots(3, 2, figsize=(12, 10))

# Position
axes[0, 0].plot(time, position[:, 0], label='x (forward)')
axes[0, 0].plot(time, position[:, 1], label='y (right)')
axes[0, 0].plot(time, position[:, 2], label='z (altitude)')
axes[0, 0].set_ylabel('Position (m)')
axes[0, 0].set_xlabel('Time (s)')
axes[0, 0].legend()
axes[0, 0].grid(True)
axes[0, 0].set_title('Position')

# Velocity
axes[0, 1].plot(time, velocity[:, 0], label='vx')
axes[0, 1].plot(time, velocity[:, 1], label='vy')
axes[0, 1].plot(time, velocity[:, 2], label='vz')
axes[0, 1].set_ylabel('Velocity (m/s)')
axes[0, 1].set_xlabel('Time (s)')
axes[0, 1].legend()
axes[0, 1].grid(True)
axes[0, 1].set_title('Velocity')

# Rotor speeds
axes[1, 0].plot(time, rotor_speeds[:, 0], label='Front1')
axes[1, 0].plot(time, rotor_speeds[:, 1], label='Front2')
axes[1, 0].plot(time, rotor_speeds[:, 2], label='Back1')
axes[1, 0].plot(time, rotor_speeds[:, 3], label='Back2')
axes[1, 0].set_ylabel('Rotor Speed (rad/s)')
axes[1, 0].set_xlabel('Time (s)')
axes[1, 0].legend()
axes[1, 0].grid(True)
axes[1, 0].set_title('Rotor Speeds')

# 3D trajectory
ax_3d = fig.add_subplot(3, 2, 5, projection='3d')
ax_3d.plot(position[:, 0], position[:, 1], position[:, 2])
ax_3d.set_xlabel('X (m)')
ax_3d.set_ylabel('Y (m)')
ax_3d.set_zlabel('Z - Altitude (m)')
ax_3d.set_title('3D Trajectory (z-up)')

# Euler angles (converted from quaternion)
from scipy.spatial.transform import Rotation
euler_angles = np.zeros((n_steps, 3))
for i in range(n_steps):
    r = Rotation.from_quat(attitude[i])
    euler_angles[i] = r.as_euler('XYZ', degrees=True)

axes[2, 1].plot(time, -euler_angles[:, 0], label='Roll') # inverted to have roll be side tilt to the right viewed from behind
axes[2, 1].plot(time, -euler_angles[:, 1], label='Pitch') # inverted to have positive pitch with nose up
axes[2, 1].plot(time, euler_angles[:, 2], label='Yaw')
axes[2, 1].set_ylabel('Angle (deg)')
axes[2, 1].set_xlabel('Time (s)')
axes[2, 1].legend()
axes[2, 1].grid(True)
axes[2, 1].set_title('Euler Angles')

plt.tight_layout()
plt.show()

print("\nSimulation complete!")
print(f"Final position: {state['x']}")
print(f"Final velocity: {state['v']}")
print(f"Final rotor speeds: {state['rotor_speeds']} rad/s")
