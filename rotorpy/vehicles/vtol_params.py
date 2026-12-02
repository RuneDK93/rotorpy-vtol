"""
Physical parameters for a VTOL (Vertical Takeoff and Landing) aircraft.
Based on Convergence like VTOL platform with 3 rotors (2 tiltable + 1 fixed).
For this design the fixed rotor is in the front and the tiltable rotors are in the back. The tiltable rotors can tilt from vertical (hover) to horizontal (forward flight).
"""
import numpy as np

vtol_params = {
    # Inertial properties
    'mass': 0.0,        # kg
    # Upscaling inertial properties for larger VTOL
    'Ixx': 0.0,       # kg*m^2 # 
    'Iyy': 0.0,       # kg*m^2 # 
    'Izz': 0.0,      # kg*m^2 #
    'Ixy': 0.0,         # kg*m^2
    'Ixz': 0.0,         # kg*m^2
    'Iyz': 0.0,         # kg*m^2

    # Frame aerodynamic properties
    'c_Dx': 0.0,        # parasitic drag in body x axis, N/(m/s)**2
    'c_Dy': 0.0,        # parasitic drag in body y axis
    'c_Dz': 0.0,        # parasitic drag in body z axis    
    
    # Wing geometry
    'S_wing': 0.0,        # wing area, m^2 
    'b': 0.0,             # wingspan, m
    'c': 0.0,           # chord, m
    'AR': 0.0,         # aspect ratio (b^2 / S_wing) 
    'e': 0.0,           # oswald efficiency factor

    # Longitudinal aerodynamic coefficients
    'C_L_0': 0.0, # Main translational lift coefficient
    'C_L_alpha': 0.0, 
    'C_L_q': 0.0,
    'C_L_delta_e': 0.0,
    
    'C_D_0': 0.0, 
    'C_D_alpha': 0.0,
    'C_D_q': 0.0,
    'C_D_delta_e': 0.0,
    'C_D_p': 0.0,     # parasitic drag coefficient
    
    'C_m_0': 0.0,
    'C_m_alpha': 0.0,
    'C_m_q': 0.0, 
    'C_m_delta_e': 0.0,
    
    # Lateral aerodynamic coefficients
    'C_Y_beta': 0.0, 
    'C_Y_p': 0.0,
    'C_Y_r': 0.0,
    'C_Y_delta_a': 0.0,
    'C_Y_delta_r': 0.0,
    
    'C_ell_beta': 0.0,
    'C_ell_p': 0.0, 
    'C_ell_r': 0.0,
    'C_ell_delta_a': 0.0,
    'C_ell_delta_r': 0.0,
    
    'C_n_beta': 0.0,
    'C_n_p': 0.0,
    'C_n_r': 0.0,
    'C_n_delta_a': 0.0,
    'C_n_delta_r': 0.0,
    
    # Stall model parameters
    'M': 0.0,
    'alpha0': np.deg2rad(0.0),
    
#    # Rotor positions (relative to CoM, in meters) (x,y,z)
    'front_rotor_pos': np.array([[0.0], [0.0], [0.0]]),
    'right_rotor_pos': np.array([[0.0], [0.0], [0.0]]),
    'left_rotor_pos': np.array([[0.0], [0.0], [0.0]]),

    'rotor_radius': 0.0,  # only used for visualization, not dynamics

    # Rear rotors thrust/torque coefficients  
    'k_eta_rear': 0.0,      # thrust coefficient N/(rad/s)**2
    'k_m_rear': 0.0,             # torque coefficient Nm/(rad/s)**2 rough estimate

    # Front rotor thrust/torque coefficients  

    'k_eta_front': 0.0,      # thrust coefficient N/(rad/s)**2    
    'k_m_front': 0.0,             # torque coefficient Nm/(rad/s)**2

    # Torque coefficients approximated as zero, since we assume dual opposite spinning motors located at each motor point.
    'k_m_rear': 0, #        # torque coefficient Nm/(rad/s)**2
    'k_m_front': 0,#        # torque coefficient Nm/(rad/s)**2

    # Motor response windows: [start_%, end_%, time_seconds]. Defines different response times for different speed ranges.
    # Implemented as constant motor acceleration within each window.
    # The dictionary must include all ranges from 0% to 100%.

    'motor_response_windows': { # defined in terms of rotor speed percentage. OBS: rotor speed and thrust are not linearly related.
        'up': [
            [0.0, 0.6, 0.0],    # 0% to 60%: x.x s
            [0.6, 0.8, 0.0],    # 60% to 80%: x.x s
            [0.8, 1.0, 0.0],    # 80% to 100%: x.x s
        ],
        'down': [
            [1.0, 0.8, 0.0],    # 100% to 80%: x.x s
            [0.8, 0.6, 0.0],    # 80% to 60%: x.x s
            [0.6, 0.0, 0.0],    # 60% to 0%: x.x s
        ]
    }, 

    'rotor_speed_min': 0.0,       # rad/s
    'rotor_speed_max': 0.0,    # rad/s
    
    # Servo parameters for tiltable rotors
    'rotor_tilt_rate' : np.radians(0.0),  # deg/s

    # OLD CONTROL SCEHEME PARAMETERS --- 1st order Motor/servo dynamics
    'k_servo': 0.0,            # servo response gain, 1/s, should probably change to rad / second for interpretability
    'tau_m': 0.0,             # motor response time, seconds
    #####

    'servo_min': np.radians(-0.0),     # minimum tilt angle  # 0 is vertical hover flight. Negative tilts slightly forward.
    'servo_max': np.radians(0.0),     # maximum tilt angle # 90 defined as horisontal flight
    
    # Environmental
    'rho': 1.2682,              # air density, kg/m^3
    'beta':0.00,                    # ground friction coefficient. Higher is larger
}

# Initial state for VTOL (RotorPy z-up convention)
# Rotor angle 0 = vertical (hover); 90° = horizontal (forward flight)
vtol_initial_state = {
    'x': np.array([0.0, 0.0, 0.0]),          # position [m] (x, y, z where z=altitude)
    'v': np.array([0.0, 0.0, 0.0]),          # velocity [m/s]
    'q': np.array([0.0, 0.0, 0.0, 1.0]),     # quaternion [i,j,k,w]
    'w': np.array([0.0, 0.0, 0.0]),          # angular velocity [rad/s]
    'wind': np.array([0.0, 0.0, 0.0]),       # wind velocity [m/s]
    'rotor_speeds': np.array([0.0, 0.0, 0.0]),  # [front, right, left] rad/s    
    'rotor_angles': np.array([0, 0]),           # [right, left] tilt angles [rad]
                                                          # 0 (0) = vertical/up (hover)
                                                          # π/2 (90°) = horizontal/forward (cruise)
}

# Initial state for VTOL (RotorPy z-up convention)
vtol_forward_state = {
    'x': np.array([0.0, 0.0, 0.0]),            # position [m] (x, y, z where z=altitude)
    'v': np.array([100.0, 0.0, 0.0]),          # velocity [m/s]
    'q': np.array([0.0, 0.0, 0.0, 1.0]),       # quaternion [i,j,k,w]
    'w': np.array([0.0, 0.0, 0.0]),            # angular velocity [rad/s]
    'wind': np.array([0.0, 0.0, 0.0]),         # wind velocity [m/s]
    'rotor_speeds': np.array([0.0, 0.0, 0.0]),  # [front, right, left] rad/s    
    'rotor_angles': np.array([np.pi/2, np.pi/2]),         # [right, left] tilt angles [rad]
                                                          # 0 (0°) = vertical/up (hover)
                                                          # π/2 (90°) = horizontal/forward (cruise)
}

# Example control for hover (rotors pointing up)
vtol_hover_control = {
    'cmd_motor_speeds': np.array([0.0, 0.0, 0.0]),  # [front, right, left] rad/s
    'cmd_rotor_angles': np.array([0, 0]),         # vertical    
    'elevator': 0.0,
    'aileron': 0.0,
    'rudder': 0.0
}

# Example control for forward flight (rear rotors tilted back)
vtol_cruise_control = {
    'cmd_motor_speeds': np.array([0.0, 0.0, 0.0]),  # [front, right, left] rad/s
    'cmd_rotor_angles': np.array([np.deg2rad(0.0), np.deg2rad(0.0)]),  # tilted back
    'elevator': 0.0,
    'aileron': 0.0,
    'rudder': 0.0
}