"""
Example usage of the VTOL class in RotorPy.
Demonstrates initialization, simulation steps, hover mode, and transition from hover to forward flight.

World Coordinate System is ENU: RotorPy convention (z-up)
- x: forward, y: right, z: up (altitude)
- Gravity acts in -z direction
- Positive z velocity means climbing
"""

"""
Angles: Defined through body to world conversion. GLU -> ENU
Roll: tilts side-to-side
Pitch: tilts forward/backward
Yaw: rotates horizontally

With RotorPy convention (GLU → ENU).
+roll = right tilt (viewed from behind / from cockpit)
+pitch = nose up
+yaw = nose rotates clockwise when viewed from above
"""

# Add the project root to Pythons module search path
import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


import numpy as np
import matplotlib.pyplot as plt
from rotorpy.vehicles.vtol import VTOL
from rotorpy.vehicles.vtol_params import vtol_params, vtol_initial_state, vtol_forward_state
from scipy.spatial.transform import Rotation

print('Starting')

# Initialize the VTOL
vtol = VTOL(
    vtol_params=vtol_params,
    initial_state=vtol_initial_state,
    control_abstraction='cmd_motor_speeds_and_tilts',
    aero=False,
    enable_ground=False
)

# Simulation parameters
dt = 0.1  # time step, seconds
t_sim = 10.0  # total simulation time, seconds
n_steps = int(t_sim / dt)

# Data storage
time = np.zeros(n_steps)
position = np.zeros((n_steps, 3))
velocity = np.zeros((n_steps, 3))
attitude = np.zeros((n_steps, 4))  # quaternion
rotor_speeds = np.zeros((n_steps, 3))
rotor_angles = np.zeros((n_steps, 2))

# Simulation types - > you can manually add your own to simulate simple maneuvers and functionalities. 
# simtype 1 Hover with vertical rotors -> then turn off rotors
# simtype 2 Hover into transition - tilt rotors forward
# simtype 3 Full Frontol Flight
# simtype 4 freefall into into wind /areo check 

simulation_type = 1

# Initialize state
if simulation_type == 3: # Initiate simtype 3 in full forward flight state
    state = vtol_forward_state.copy()
else:
    state = vtol_initial_state.copy()    

for i in range(n_steps):
    t = i * dt
    time[i] = t

    if simulation_type == 1: # Hover
        if t < 2: 

            speed = 2050.0
            control = {                       
            'cmd_motor_speeds': np.array([speed, speed, speed]),                                
            'cmd_rotor_angles': np.array([0, 0]),  # vertical                    
            'elevator': 0.0,
            'aileron': 0.0,
            'rudder': 0.0}      

        elif 2 <= t < 8:
            speed = 2050.0
            control = {                       
            'cmd_motor_speeds': np.array([speed, speed, speed]),                                
            'cmd_rotor_angles': np.array([0, 0]),  # vertical          
            
            'elevator': 0.0,
            'aileron': 0.0,
            'rudder': 0.0}  
        else:
            speed = 0.0
            control = {                       
            'cmd_motor_speeds': np.array([speed, speed, speed]),                                
            'cmd_rotor_angles': np.array([0, 0]),  # vertical                    
            'elevator': 0.0,
            'aileron': 0.0,
            'rudder': 0.0}              

    if simulation_type == 2: # Hover -> Transition
        if t < 8:        
            speed = 2050.0
            control = {                       
            'cmd_motor_speeds': np.array([speed, speed, speed]),                                
            'cmd_rotor_angles': np.array([0, 0]),  # vertical                    
            'elevator': 0.0,
            'aileron': 0.0,
            'rudder': 0.0}
        else:
            progress = (t - 8.0) / 8.0  # 0 to 1
            #tilt_angle = np.pi/2 - progress * (np.pi/2 - np.deg2rad(5))
            tilt_angle = 0 + progress * (np.pi/2 - np.deg2rad(5))

            # Increase front rotor speed as we tilt forward for forward thrust
            # Decrease rear slightly as fronts provide more vertical component
            front_speed = speed 
            rear_speed = speed - progress * speed
            
            control = {
                'cmd_motor_speeds': np.array([rear_speed, front_speed, front_speed]),
                'cmd_rotor_angles': np.array([tilt_angle, tilt_angle]),
                'elevator': 0,
                'aileron': 0.0,
                'rudder': 0.0
            }         

    if simulation_type == 3: # Full Frontol Flight
        if t < t_sim: 
            # Forward flight phase
            speed = 2500
            control = {
                'cmd_motor_speeds': np.array([0.0, speed, speed]),
                'cmd_rotor_angles': np.array([np.pi/2, np.pi/2]),                
                'elevator':0.1,
                'aileron': 0.0,
                'rudder': 0.0}
  
    
    if simulation_type == 4: # freefall/standstill + wind in various directions. Need to enabe aerodynamics for this to work
        if t < 8:        
            speed = 0.0            
            control = {                       
            'cmd_motor_speeds': np.array([speed, speed, speed]),                                
            'cmd_rotor_angles': np.array([0, 0]),  # vertical                    
            'elevator': 0.0,
            'aileron': 0.0,
            'rudder': 0.0}   
            state['wind'] = np.array([0.0, 0.0, 100.0])  

        else:
            state['wind'] = np.array([100.0, 0.0, 0.0])  


    # Store data
    position[i] = state['x']
    velocity[i] = state['v']
    attitude[i] = state['q']
    rotor_speeds[i] = state['rotor_speeds']
    rotor_angles[i] = state['rotor_angles']
    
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
axes[1, 0].plot(time, rotor_speeds[:, 0], label='Front')
axes[1, 0].plot(time, rotor_speeds[:, 1], label='Right')
axes[1, 0].plot(time, rotor_speeds[:, 2], label='Left')
axes[1, 0].set_ylabel('Rotor Speed (rad/s)')
axes[1, 0].set_xlabel('Time (s)')
axes[1, 0].legend()
axes[1, 0].grid(True)
axes[1, 0].set_title('Rotor Speeds')

# Rotor tilt angles
axes[1, 1].plot(time, np.rad2deg(rotor_angles[:, 0]), label='Right')
axes[1, 1].plot(time, np.rad2deg(rotor_angles[:, 1]), label='Left')
axes[1, 1].set_ylabel('Tilt Angle (deg)')
axes[1, 1].set_xlabel('Time (s)')
axes[1, 1].legend()
axes[1, 1].grid(True)
axes[1, 1].set_title('Rotor Tilt Angles')
axes[1, 1].axhline(90, color='k', linestyle='--', alpha=0.3, label='Vertical')
axes[1, 1].axhline(15, color='r', linestyle='--', alpha=0.3, label='Forward flight')

# 3D trajectory
ax_3d = fig.add_subplot(3, 2, 5, projection='3d')
ax_3d.plot(position[:, 0], position[:, 1], position[:, 2])
ax_3d.set_xlabel('X (m)')
ax_3d.set_ylabel('Y (m)')
ax_3d.set_zlabel('Z - Altitude (m)')
ax_3d.set_title('3D Trajectory')

from scipy.spatial.transform import Rotation as R

euler_angles = np.zeros((n_steps, 3))
for i in range(n_steps):
    r = Rotation.from_quat(attitude[i])
    euler_angles[i] = r.as_euler('XYZ', degrees=True)

axes[2, 1].plot(time, -euler_angles[:, 0], label='Roll') #  inverted to have roll be side tilt to the right viewed from behind
axes[2, 1].plot(time, -euler_angles[:, 1], label='Pitch') # There is a mismatch between euler convention and rotorpy convnetion. We want nose up to be pitch positive
axes[2, 1].plot(time, euler_angles[:, 2], label='Yaw')
axes[2, 1].set_ylabel('Angle (deg)')
axes[2, 1].set_xlabel('Time (s)')
axes[2, 1].legend()
axes[2, 1].grid(True)
axes[2, 1].set_title('Euler Angles (Aerospace Convention)')

plt.tight_layout()
plt.show()

print("\nSimulation complete!")
print(f"Final position: {state['x']}")
print(f"Final velocity: {state['v']}")
print(f"Final rotor speeds: {state['rotor_speeds']} rad/s")
print(f"Final tilt angles: {np.rad2deg(state['rotor_angles'])} degrees")