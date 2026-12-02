"""
VTOL vehicle class for RotorPy simulation framework.
Implements a 3-rotor VTOL with tiltable rear rotors and fixed front rotor.

Coordinate System: RotorPy convention (z-up)
- x: forward
- y: right
- z: up (altitude, positive is above ground)
"""

import numpy as np
from numpy.linalg import inv, norm
import scipy.integrate
from scipy.spatial.transform import Rotation
from typing import Dict

def quat_dot(quat, omega):
    """
    Quaternion derivative given angular velocity.
    
    Parameters:
        quat: [i,j,k,w] quaternion
        omega: angular velocity of body in body axes
    Returns:
        quat_dot: [i,j,k,w] quaternion derivative
    """
    (q0, q1, q2, q3) = (quat[0], quat[1], quat[2], quat[3])
    G = np.array([[ q3,  q2, -q1, -q0],
                  [-q2,  q3,  q0, -q1],
                  [ q1, -q0,  q3, -q2]])
    quat_dot = 0.5 * G.T @ omega
    return quat_dot


class VTOL(object):
    """
    VTOL forward dynamics model with 3 rotors (2 tiltable + 1 fixed).
    
    States: [position, velocity, attitude, body rates, wind, rotor speeds, rotor angles]
    
    Parameters:
        vtol_params: dictionary containing relevant physical parameters
        initial_state: initial state of the vehicle
        control_abstraction: control mode (see options below)
        aero: boolean for aerodynamic drag forces
        enable_ground: boolean for ground contact
        integrator_kwargs: kwargs for scipy.integrate.solve_ivp
        
    Control abstractions:
        'cmd_motor_speeds_and_tilts': Direct motor speed and tilt angle control
        'cmd_motor_thrusts_and_tilts': Motor thrust and tilt angle control
        'cmd_vtol': High-level VTOL command (collective thrust, moments, tilts)
    """
    
    def __init__(self, 
                 vtol_params,
                 initial_state = None,
                 control_abstraction='cmd_motor_speeds_and_tilts',
                 aero=True,
                 enable_ground=False,
                 integrator_kwargs=None):
        """
        Initialize VTOL physical parameters.
        """
        # Inertial parameters
        self.mass = vtol_params['mass']
        self.Ixx = vtol_params['Ixx']
        self.Iyy = vtol_params['Iyy']
        self.Izz = vtol_params['Izz']
        self.Ixy = vtol_params.get('Ixy', 0.0)
        self.Ixz = vtol_params.get('Ixz', 0.0)
        self.Iyz = vtol_params.get('Iyz', 0.0)
        
        # Frame aerodynamic parameters
        self.c_Dx = vtol_params.get('c_Dx', 0.0)
        self.c_Dy = vtol_params.get('c_Dy', 0.0)
        self.c_Dz = vtol_params.get('c_Dz', 0.0)
        
        # Wing parameters
        self.S_wing = vtol_params['S_wing']
        self.b = vtol_params['b']  # wingspan
        self.c = vtol_params['c']  # chord
        self.AR = vtol_params['AR']  # aspect ratio
        self.e = vtol_params['e']  # oswald efficiency
        
        # Aerodynamic coefficients (longitudinal)
        self.C_L_0 = vtol_params['C_L_0']
        self.C_L_alpha = vtol_params['C_L_alpha']
        self.C_L_q = vtol_params['C_L_q']
        self.C_L_delta_e = vtol_params['C_L_delta_e']
        self.C_D_0 = vtol_params['C_D_0']
        self.C_D_alpha = vtol_params.get('C_D_alpha', 0.0)
        self.C_D_q = vtol_params.get('C_D_q', 0.0)
        self.C_D_delta_e = vtol_params.get('C_D_delta_e', 0.0)
        self.C_D_p = vtol_params.get('C_D_p', 0.0)
        self.C_m_0 = vtol_params['C_m_0']
        self.C_m_alpha = vtol_params['C_m_alpha']
        self.C_m_q = vtol_params['C_m_q']
        self.C_m_delta_e = vtol_params['C_m_delta_e']
        
        # Aerodynamic coefficients (lateral)
        self.C_Y_beta = vtol_params.get('C_Y_beta', 0.0)
        self.C_Y_p = vtol_params.get('C_Y_p', 0.0)
        self.C_Y_r = vtol_params.get('C_Y_r', 0.0)
        self.C_Y_delta_a = vtol_params.get('C_Y_delta_a', 0.0)
        self.C_Y_delta_r = vtol_params.get('C_Y_delta_r', 0.0)
        
        self.C_ell_beta = vtol_params.get('C_ell_beta', 0.0)
        self.C_ell_p = vtol_params.get('C_ell_p', 0.0)
        self.C_ell_r = vtol_params.get('C_ell_r', 0.0)
        self.C_ell_delta_a = vtol_params.get('C_ell_delta_a', 0.0)
        self.C_ell_delta_r = vtol_params.get('C_ell_delta_r', 0.0)
        
        self.C_n_beta = vtol_params.get('C_n_beta', 0.0)
        self.C_n_p = vtol_params.get('C_n_p', 0.0)
        self.C_n_r = vtol_params.get('C_n_r', 0.0)
        self.C_n_delta_a = vtol_params.get('C_n_delta_a', 0.0)
        self.C_n_delta_r = vtol_params.get('C_n_delta_r', 0.0)
        
        # Stall parameters
        self.M = vtol_params.get('M', 50.0)
        self.alpha0 = vtol_params.get('alpha0', np.deg2rad(15))
        
        # Rotor parameters
        self.num_rotors = 3
        self.front_rotor_pos = vtol_params['front_rotor_pos']  # Fixed rotor at nose
        self.right_rotor_pos = vtol_params['right_rotor_pos']  # Tiltable rotor at tail
        self.left_rotor_pos = vtol_params['left_rotor_pos']    # Tiltable rotor at tail
        
        # Rotor spin directions
        self.rotor_directions = vtol_params.get('rotor_directions', np.array([1, 1, 1]))
        
        # Rotor thrust/torque coefficients (front is fixed, rear are tiltable)
        self.k_eta_front = vtol_params['k_eta_front']  # Front fixed rotor
        self.k_m_front = vtol_params['k_m_front']
        self.k_eta_rear = vtol_params['k_eta_rear']    # Rear tiltable rotors
        self.k_m_rear = vtol_params['k_m_rear']
        
        # Motor parameters
        self.tau_m = vtol_params.get('tau_m', 0.01)

        self.rotor_speed_min = vtol_params.get('rotor_speed_min', 0)
        self.rotor_speed_max = vtol_params.get('rotor_speed_max', 2500)
                

        # Motor acceleration limits defined by speed ranges and traversal times
        # Format: [start_%, end_%, traversal_time_seconds]
        self.motor_response_windows = vtol_params.get('motor_response_windows', {
            'up': [
                [0.0, 0.6, 2.5],    # 0% to 60% in exactly 2.5s
                [0.6, 0.8, 1.0],    # 60% to 80% in exactly 1.0s
                [0.8, 1.0, 1.5],    # 80% to 100% in exactly 1.5s
            ],
            'down': [
                [1.0, 0.8, 0.5],    # 100% to 80% in exactly 0.5s
                [0.8, 0.6, 0.5],    # 80% to 60% in exactly 0.5s
                [0.6, 0.0, 1.0],    # 60% to 0% in exactly 1.0s
            ]
        })

        # Convert windows to acceleration rates (computed once at init)
        self.motor_accel_rates_up = []
        self.motor_accel_rates_down = []

        for window in self.motor_response_windows['up']:
            start_pct, end_pct, time = window
            delta_speed = (end_pct - start_pct) * self.rotor_speed_max
            rate = delta_speed / time  # rad/s²
            self.motor_accel_rates_up.append([start_pct, end_pct, rate])

        for window in self.motor_response_windows['down']:
            start_pct, end_pct, time = window
            delta_speed = abs(start_pct - end_pct) * self.rotor_speed_max
            rate = delta_speed / time  # rad/s²
            self.motor_accel_rates_down.append([start_pct, end_pct, rate])


 
        # Servo parameters for tiltable rotors
        self.k_servo = vtol_params.get('k_servo', 10.0)

        self.rotor_tilt_rate = vtol_params.get('rotor_tilt_rate', 10.0)  # deg/s (constant tilt speed)

        self.servo_min = vtol_params.get('servo_min', np.radians(0))
        self.servo_max = vtol_params.get('servo_max', np.radians(90))  
            

        # Constants
        self.inertia = np.array([[self.Ixx, self.Ixy, self.Ixz],
                                 [self.Ixy, self.Iyy, self.Iyz],
                                 [self.Ixz, self.Iyz, self.Izz]])
        self.inv_inertia = inv(self.inertia)
        self.g = 9.81
        self.rho = vtol_params.get('rho', 1.2682)
        self.beta = vtol_params.get('beta',0)        
        # Weight in RotorPy z-up convention (gravity acts in negative z direction)
        self.weight = np.array([0, 0, -self.mass * self.g])
        
        self.drag_matrix = np.array([[self.c_Dx, 0, 0],
                                     [0, self.c_Dy, 0],
                                     [0, 0, self.c_Dz]])
        
        # Set initial state
        if initial_state is None:
            initial_state = {
                'x': np.array([0, 0, 0]),
                'v': np.zeros(3),
                'q': np.array([0, 0, 0, 1]),
                'w': np.zeros(3),
                'wind': np.array([0, 0, 0]),
                'rotor_speeds': np.array([1000, 1000, 1000]),  # [front, right, left]
                'rotor_angles': np.array([0, 0])  # [right, left] in radians

            }
        self.initial_state = initial_state
        
        self.control_abstraction = control_abstraction
        self.aero = aero
        self._enable_ground = enable_ground
        
        # Integrator settings
        if integrator_kwargs is None:
            self.integrator_kwargs = {'method': 'RK45'}
        else:
            self.integrator_kwargs = integrator_kwargs
    
    def step(self, state, control, t_step):
        """
        Integrate dynamics forward from state given constant control for time t_step.
        """
        cmd_rotor_speeds, cmd_rotor_angles = self.get_cmd_motor_speeds_and_tilts(state, control)
        
        # Clip commanded values
        cmd_rotor_speeds = np.clip(cmd_rotor_speeds, self.rotor_speed_min, self.rotor_speed_max)
        cmd_rotor_angles = np.clip(cmd_rotor_angles, self.servo_min, self.servo_max)
        
        # Extract control surface deflections
        elevator = control.get('elevator', 0.0)
        aileron = control.get('aileron', 0.0)
        rudder = control.get('rudder', 0.0)
        
        # Form autonomous ODE
        def s_dot_fn(t, s):
            return self._s_dot_fn(t, s, cmd_rotor_speeds, cmd_rotor_angles, 
                                 elevator, aileron, rudder)
        
        s = VTOL._pack_state(state)
        
        # Integrate
        sol = scipy.integrate.solve_ivp(
            s_dot_fn,
            (0.0, t_step),
            s,
            **self.integrator_kwargs
        )
        s = sol['y'][:, -1]
        
        # Unpack state
        state = VTOL._unpack_state(s)
        
        # Re-normalize quaternion
        state['q'] = state['q'] / norm(state['q'])
        
        # Ground handling
        if self._enable_ground and self._on_ground(state):
            state = self._handle_vehicle_on_ground(state)
        
        return state
    
    def _s_dot_fn(self, t, s, cmd_rotor_speeds, cmd_rotor_angles, 
                  elevator, aileron, rudder):
        """
        Compute derivative of state for VTOL.
        """
        state = VTOL._unpack_state(s)
        
        rotor_speeds = state['rotor_speeds']
        rotor_angles = state['rotor_angles']
        inertial_velocity = state['v']
        wind_velocity = state['wind']
        
        R = Rotation.from_quat(state['q']).as_matrix()
        
       # # Window approach
        # Compute adaptive acceleration rates for each rotor
        accel_rates = np.array([
            self._get_motor_acceleration_rate(rotor_speeds[i], cmd_rotor_speeds[i])
            for i in range(len(rotor_speeds))
        ])
        # Compute acceleration with rate limiting
        # Don't overshoot the target
        rotor_errors = cmd_rotor_speeds - rotor_speeds
        rotor_accel = np.sign(rotor_errors) * np.minimum(
            np.abs(accel_rates),
            np.abs(rotor_errors) * 10.0  # Slow down as we approach target
        )

       # # Rotor angle derivative (constant-rate tilt)
        angle_error = cmd_rotor_angles - rotor_angles
        rotor_angle_dot = np.sign(angle_error) * self.rotor_tilt_rate
       # # Stop exactly at the target (no overshoot)
        rotor_angle_dot[np.abs(angle_error) < 1e-3] = 0.0        
        


        # OLD CONTROL SCHEME with 1st order Motor/servo dynamics
        # Rotor angle derivative (servo dynamics) - old first oder model
        #rotor_angle_dot = self.k_servo * (cmd_rotor_angles - rotor_angles)

        # Rotor speed derivative (motor dynamics)
        #rotor_accel = (1/self.tau_m) * (cmd_rotor_speeds - rotor_speeds)
        ##########


        # Position derivative
        x_dot = state['v']
        
        # Orientation derivative
        q_dot = quat_dot(state['q'], state['w'])
        
        # Compute airspeed vector in body frame
        body_airspeed_vector = R.T @ (inertial_velocity - wind_velocity)
        
        # Compute total wrench in body frame
        (FtotB, MtotB) = self.compute_body_wrench(state['w'], rotor_speeds, 
                                                   rotor_angles, body_airspeed_vector,
                                                   elevator, aileron, rudder)
        
    
        # Rotate force to inertial frame
        Ftot = R @ FtotB
        
        # Ground reaction force
        if self._enable_ground and self._on_ground(state):
            total_force_no_ground = self.weight + Ftot
            # In z-up convention, check if net force is downward (negative z)
            if total_force_no_ground[2] < 0:
                ground_normal_force = np.array([0, 0, -total_force_no_ground[2]])
                Ftot += ground_normal_force
        
        # Velocity derivative
        v_dot = (self.weight + Ftot) / self.mass
        
        # Angular velocity derivative
        w = state['w']
        w_hat = VTOL.hat_map(w)
        w_dot = self.inv_inertia @ (MtotB - w_hat @ (self.inertia @ w))
        
        # Wind (handled externally)
        wind_dot = np.zeros(3)
        
        # Pack derivatives
        s_dot = np.zeros(21)
        s_dot[0:3] = x_dot
        s_dot[3:6] = v_dot
        s_dot[6:10] = q_dot
        s_dot[10:13] = w_dot
        s_dot[13:16] = wind_dot
        s_dot[16:19] = rotor_accel
        s_dot[19:21] = rotor_angle_dot
        
        return s_dot
    
    def compute_body_wrench(self, body_rates, rotor_speeds, rotor_angles, 
                           body_airspeed_vector, elevator=0.0, aileron=0.0, rudder=0.0):


        """
        Compute forces and moments acting on VTOL in body frame.
        Uses RotorPy z-up convention (z points up, rotors produce positive thrust in +z direction).
    
        TILT CONVENTION:
        - angle = 0 (0°) → thrust points straight up (hover mode)
        - angle = π/2 (90°) → thrust points forward in +x direction (cruise mode)
    
        Returns:
            FtotB: Total force in body frame (3,)
            MtotB: Total moment in body frame (3,)
        """

        # Initialize forces and moments
        FtotB = np.zeros(3)
        MtotB = np.zeros(3)
        
        # Compute airspeed and aerodynamic angles
        Va = np.linalg.norm(body_airspeed_vector)
        ur = body_airspeed_vector[0]  # Forward velocity component
        vr = body_airspeed_vector[1]  # Right velocity component
        wr = body_airspeed_vector[2]  # Up velocity component

        #Alpha: Angle of attack - the angle between the aircraft's longitudinal axis (x-axis) and the relative wind in the x-z plane. 
        # Positive when nose is pitched up relative to airflow.
        #
        # Beta: Sideslip angle - the angle between the aircraft's longitudinal axis and the relative wind in the x-y plane. 
        # Indicates sideways motion.
#        if ur == 0:
#            alpha = np.sign(wr) * np.pi/2
#        else:
#            alpha = np.arctan(wr/ur)
#        
#        if Va == 0:
#            beta = np.sign(vr) * np.pi/2
#        else:
#            beta = np.arcsin(vr/Va)

        # Angle of attack (alpha): rotation in x-z plane
        # Positive when nose points up relative to airflow
        if abs(ur) < 1e-6:
            alpha = np.sign(wr) * np.pi/2 if abs(wr) > 1e-6 else 0.0
        else:
            alpha = np.arctan2(wr, ur)

        # Sideslip angle (beta): rotation in x-y plane
        # Positive when nose points right relative to airflow
        if Va < 1e-6:
            beta = 0.0
        else:
            beta = np.arcsin(np.clip(vr/Va, -1.0, 1.0))




        
        # --- Rotor forces and moments ---
        # NOTE: Rotor layout:
        # - Front rotor: fixed, non-tiltable at nose (located +x direction from COM)
        # - Right/Left rotors: tiltable at tail (located at -x direction from COM)
        # 
        # Tilt angle convention for REAR rotors:

        # angle=0 → [0,0,1] (vertical up), angle=π/2 → [1,0,0] (horizontal forward)

        # Front rotor (fixed, pointing up in body frame at nose)
        front_speed = rotor_speeds[0]
        T_front = self.k_eta_front * front_speed**2
        Q_front = self.k_m_front * front_speed**2
        
        F_front = T_front * np.array([0, 0, 1])  # Thrust in +z (up)
        # Apply reaction torque based on spin direction
        M_front = self.rotor_directions[0] * Q_front * np.array([0, 0, 1]) + np.cross(self.front_rotor_pos.flatten(), F_front)
        
        FtotB += F_front
        MtotB += M_front

        # Right rotor (tiltable, at tail)
        # angle=0 → [0,0,1] (vertical up), angle=π/2 → [1,0,0] (horizontal forward)
        right_speed = rotor_speeds[1]
        right_angle = rotor_angles[0]
        T_right = self.k_eta_rear * right_speed**2
        Q_right = self.k_m_rear * right_speed**2
        
        # Thrust direction based on tilt angle
        # angle=0 → [0,0,1] (vertical up)
        # angle=π/2 → [1,0,0] (horizontal forward)
        u_right = np.array([np.sin(right_angle), 0, np.cos(right_angle)])  
        F_right = T_right * u_right
        M_right = self.rotor_directions[1] * Q_right * u_right + np.cross(self.right_rotor_pos.flatten(), F_right)
    
        FtotB += F_right
        MtotB += M_right

        # Left rotor (tiltable, at tail)
        left_speed = rotor_speeds[2]
        left_angle = rotor_angles[1]
        T_left = self.k_eta_rear * left_speed**2
        Q_left = self.k_m_rear * left_speed**2
        
        u_left = np.array([np.sin(left_angle), 0, np.cos(left_angle)])  
        F_left = T_left * u_left
        # Apply reaction torque based on spin direction
        M_left = self.rotor_directions[2] * Q_left * u_left + np.cross(self.left_rotor_pos.flatten(), F_left)
        
        FtotB += F_left
        MtotB += M_left
        
        # --- Aerodynamic forces (if enabled) ---
        if self.aero and Va > 0.1:
#            qbar = 0.5 * self.rho * Va**2
#            
#            # Limit qbar to prevent numerical issues during extreme maneuvers
#            qbar = min(qbar, 1000.0)  # Safety limit
#            
#            ca = np.cos(alpha)
#            sa = np.sin(alpha)
#            
#            # Non-dimensionalized rates (with safety limits)
#            if Va > 0.1:
#                p_nd = np.clip(body_rates[0] * self.b / (2 * Va), -10, 10)
#                q_nd = np.clip(body_rates[1] * self.c / (2 * Va), -10, 10)
#                r_nd = np.clip(body_rates[2] * self.b / (2 * Va), -10, 10)
#            else:
#                p_nd = 0.0
#                q_nd = 0.0
#                r_nd = 0.0
#            
#            # Lift and drag with stall model
#            tmp1 = np.exp(-self.M * (alpha - self.alpha0))
#            tmp2 = np.exp(self.M * (alpha + self.alpha0))
#            sigma = (1 + tmp1 + tmp2) / ((1 + tmp1) * (1 + tmp2))
#            
#            CL = (1 - sigma) * (self.C_L_0 + self.C_L_alpha * alpha) \
#                 + sigma * 2 * np.sign(alpha) * sa**2 * ca
#            CL += self.C_L_q * q_nd + self.C_L_delta_e * elevator
#            
#            CD = (1 - sigma) * (self.C_D_0 + ((self.C_L_0 + self.C_L_alpha * alpha)**2) \
#                 / (np.pi * self.e * self.AR)) + sigma * 2 * np.sign(alpha) * sa**2
#            CD += self.C_D_q * q_nd + self.C_D_delta_e * elevator
#            
#            F_lift = qbar * self.S_wing * CL
#            F_drag = qbar * self.S_wing * CD
#            
#            # Transform to body frame (z-up convention)
#            # Lift acts perpendicular to velocity, in the +z direction when alpha=0
#            # Drag opposes velocity direction
#            fx_aero = -ca * F_drag + sa * F_lift
#            fz_aero = -sa * F_drag + ca * F_lift  # Changed sign for z-up
#            fy_aero = qbar * self.S_wing * (self.C_Y_beta * beta + self.C_Y_p * p_nd \
#                      + self.C_Y_r * r_nd + self.C_Y_delta_a * aileron + self.C_Y_delta_r * rudder)
#            
#            FtotB += np.array([fx_aero, fy_aero, fz_aero])
#            
#            # Aerodynamic moments
#            Mx_aero = qbar * self.S_wing * self.b * (self.C_ell_beta * beta + self.C_ell_p * p_nd \
#                      + self.C_ell_r * r_nd + self.C_ell_delta_a * aileron + self.C_ell_delta_r * rudder)
#            My_aero = qbar * self.S_wing * self.c * (self.C_m_0 + self.C_m_alpha * alpha \
#                      + self.C_m_q * q_nd + self.C_m_delta_e * elevator)
#            Mz_aero = qbar * self.S_wing * self.b * (self.C_n_beta * beta + self.C_n_p * p_nd \
#                      + self.C_n_r * r_nd + self.C_n_delta_a * aileron + self.C_n_delta_r * rudder)
#            
#            MtotB += np.array([Mx_aero, My_aero, Mz_aero])
            
            # Dynamic pressure
            qbar = 0.5 * self.rho * Va**2
            qbar = min(qbar, 1000.0)  # Safety limit
            
            ca = np.cos(alpha)
            sa = np.sin(alpha)
            
            # Non-dimensionalized angular rates (for rate-dependent effects)
            if Va > 0.1:
                p_nd = np.clip(body_rates[0] * self.b / (2 * Va), -10, 10)
                q_nd = np.clip(body_rates[1] * self.c / (2 * Va), -10, 10)
                r_nd = np.clip(body_rates[2] * self.b / (2 * Va), -10, 10)
            else:
                p_nd = q_nd = r_nd = 0.0
            
            # --- Lift coefficient with stall model ---
            # Smooth transition between linear (unstalled) and nonlinear (stalled) regions
            tmp1 = np.exp(-self.M * (alpha - self.alpha0))
            tmp2 = np.exp(self.M * (alpha + self.alpha0))
            sigma = (1 + tmp1 + tmp2) / ((1 + tmp1) * (1 + tmp2))
            
            # Linear lift (small angles)
            CL_linear = self.C_L_0 + self.C_L_alpha * alpha
            # Nonlinear lift (stalled, flat plate theory)
            CL_stall = 2 * np.sign(alpha) * sa**2 * ca
            # Blend between linear and stalled
            CL = (1 - sigma) * CL_linear + sigma * CL_stall
            # Add pitch rate and elevator contributions
            CL += self.C_L_q * q_nd + self.C_L_delta_e * elevator
            
            # --- Drag coefficient ---
            # Induced drag from lift (parabolic drag polar)
            CD_induced = (CL**2) / (np.pi * self.e * self.AR)
            # Total drag (linear region)
            CD_linear = self.C_D_0 + CD_induced
            # Stalled drag (higher, flat plate)
            CD_stall = 2 * np.sign(alpha) * sa**2
            # Blend between linear and stalled
            CD = (1 - sigma) * CD_linear + sigma * CD_stall
            # Add pitch rate and elevator contributions
            CD += self.C_D_q * q_nd + self.C_D_delta_e * elevator
            
            # --- Force magnitudes ---
            F_lift = qbar * self.S_wing * CL
            F_drag = qbar * self.S_wing * CD
            
            # --- Transform to body frame (z-up convention) ---
            # Lift acts perpendicular to airflow, in the body z direction when alpha=0
            # Drag opposes the airflow direction
            # When alpha=0: drag along -x, lift along +z
            # When alpha>0 (nose up): lift rotates forward, drag rotates up
            fx_aero = -ca * F_drag + sa * F_lift
            fz_aero = -sa * F_drag + ca * F_lift
            
            # Lateral force (sideslip effects)
            fy_aero = qbar * self.S_wing * (
                self.C_Y_beta * beta + 
                self.C_Y_p * p_nd + 
                self.C_Y_r * r_nd + 
                self.C_Y_delta_a * aileron + 
                self.C_Y_delta_r * rudder
            )
            
            FtotB += np.array([fx_aero, fy_aero, fz_aero])
            
            # --- Aerodynamic moments ---
            # Roll moment (around x-axis)
            Mx_aero = qbar * self.S_wing * self.b * (
                self.C_ell_beta * beta + 
                self.C_ell_p * p_nd + 
                self.C_ell_r * r_nd + 
                self.C_ell_delta_a * aileron + 
                self.C_ell_delta_r * rudder
            )
            
            # Pitch moment (around y-axis)
            My_aero = qbar * self.S_wing * self.c * (
                self.C_m_0 + 
                self.C_m_alpha * alpha + 
                self.C_m_q * q_nd + 
                self.C_m_delta_e * elevator
            )
            
            # Yaw moment (around z-axis)
            Mz_aero = qbar * self.S_wing * self.b * (
                self.C_n_beta * beta + 
                self.C_n_p * p_nd + 
                self.C_n_r * r_nd + 
                self.C_n_delta_a * aileron + 
                self.C_n_delta_r * rudder
            )
            
            MtotB += np.array([Mx_aero, My_aero, Mz_aero])

            # Parasitic drag (separate from wing drag)
            if np.any(self.drag_matrix):
                D_parasitic = -np.linalg.norm(body_airspeed_vector) * self.drag_matrix @ body_airspeed_vector
                FtotB += D_parasitic
            
   
        return (FtotB, MtotB)
    
    def get_cmd_motor_speeds_and_tilts(self, state, control):
        """
        Extract commanded motor speeds and tilt angles from control dict.
        """
        if self.control_abstraction == 'cmd_motor_speeds_and_tilts':
            cmd_rotor_speeds = control['cmd_motor_speeds']  # [front, right, left]
            cmd_rotor_angles = control['cmd_rotor_angles']  # [right, left]
        elif self.control_abstraction == 'cmd_motor_thrusts_and_tilts':
            # Convert thrusts to speeds
            thrusts = control['cmd_motor_thrusts']
            cmd_rotor_speeds = np.zeros(3)
            cmd_rotor_speeds[0] = np.sqrt(np.abs(thrusts[0]) / self.k_eta_front) * np.sign(thrusts[0])
            cmd_rotor_speeds[1] = np.sqrt(np.abs(thrusts[1]) / self.k_eta_rear) * np.sign(thrusts[1])
            cmd_rotor_speeds[2] = np.sqrt(np.abs(thrusts[2]) / self.k_eta_rear) * np.sign(thrusts[2])
            cmd_rotor_angles = control['cmd_rotor_angles']
        else:
            raise ValueError(f"Control abstraction '{self.control_abstraction}' not implemented")
        
        return cmd_rotor_speeds, cmd_rotor_angles
    
    def _on_ground(self, state):
        """Check if vehicle is on the ground (z-up convention)."""
        return state['x'][2] <= 0.001
    
    def _handle_vehicle_on_ground(self, state):
        """Handle vehicle state while on ground (z-up convention)."""
        state['x'][2] = 0.0
        # Prevent downward velocity (negative z velocity)
        if state['v'][2] < 0.0:
            state['v'][2] = 0.0
        # Horizontal friction
        state['v'][0:2] = (1.0 - self.beta) * state['v'][0:2]
        # Zero angular velocity and flatten attitude
        state['w'] = np.zeros(3)
        state['q'] = self.flatten_attitude(state['q'])
        return state
    

    def _get_motor_acceleration_rate(self, current_speed, target_speed):
        """
        Get motor acceleration rate based on current speed and target.
        Returns a rate in rad/s² that gives linear speed change.
        
        Parameters:
            current_speed: Current rotor speed (scalar or array)
            target_speed: Commanded rotor speed (scalar or array)
        
        Returns:
            rate: Acceleration rate in rad/s² (positive or negative)
        """
        # Normalize speeds to [0, 1] range
        current_norm = current_speed / self.rotor_speed_max
        target_norm = target_speed / self.rotor_speed_max
        
        # Handle array inputs
        is_array = isinstance(current_norm, np.ndarray)
        if not is_array:
            current_norm = np.array([current_norm])
            target_norm = np.array([target_norm])
        
        rates = np.zeros_like(current_norm)
        
        for i in range(len(current_norm)):
            curr = np.clip(current_norm[i], 0.0, 1.0)
            tgt = np.clip(target_norm[i], 0.0, 1.0)
            
            # No change
            if abs(tgt - curr) < 1e-6:
                rates[i] = 0.0
                continue
            
            # Determine direction and select appropriate rate table
            if tgt > curr:
                # Spinning up
                rate_table = self.motor_accel_rates_up
            else:
                # Spinning down
                rate_table = self.motor_accel_rates_down
            
            # Find which window the CURRENT speed is in
            found = False
            for window in rate_table:
                start_pct, end_pct, accel_rate = window
                
                if tgt > curr:  # Spinning up
                    if start_pct <= curr < end_pct:
                        rates[i] = accel_rate
                        found = True
                        break
                else:  # Spinning down
                    if end_pct < curr <= start_pct:
                        rates[i] = -accel_rate  # Negative for deceleration
                        found = True
                        break
            
            if not found:
                # Fallback: use first window's rate
                if len(rate_table) > 0:
                    rates[i] = rate_table[0][2] if tgt > curr else -rate_table[0][2]
                else:
                    rates[i] = 1000.0 if tgt > curr else -1000.0
        
        return rates[0] if not is_array else rates





    @staticmethod
    def hat_map(s):
        """Skew-symmetric matrix from vector."""
        return np.array([[0, -s[2], s[1]],
                        [s[2], 0, -s[0]],
                        [-s[1], s[0], 0]])
    
    @staticmethod
    def flatten_attitude(quaternion):
        """Set roll and pitch to 0 while keeping yaw."""
        _, _, heading = Rotation.from_quat(quaternion).as_euler('XYZ', degrees=False)
        flattened_rotation = Rotation.from_euler('Z', heading, degrees=False)
        return flattened_rotation.as_quat()
    
    @staticmethod
    def _pack_state(state):
        """Convert state dict to vector."""
        s = np.zeros(21)
        s[0:3] = state['x']
        s[3:6] = state['v']
        s[6:10] = state['q']
        s[10:13] = state['w']
        s[13:16] = state['wind']
        s[16:19] = state['rotor_speeds']
        s[19:21] = state['rotor_angles']
        return s
    
    @staticmethod
    def _unpack_state(s):
        """Convert vector to state dict."""
        state = {
            'x': s[0:3],
            'v': s[3:6],
            'q': s[6:10],
            'w': s[10:13],
            'wind': s[13:16],
            'rotor_speeds': s[16:19],
            'rotor_angles': s[19:21]
        }
        return state
      

    



"""
Batched VTOL vehicle class for parallel RL training.
Implements PyTorch-based batched dynamics for 3-rotor VTOL.
"""

import numpy as np
import torch
from torchdiffeq import odeint
import roma
from typing import Dict, List


def quat_dot_torch(quat, omega):
    """
    Parameters:
        quat: (...,[i,j,k,w])
        omega: angular velocity of body in body axes: (...,3)
    Returns:
        quat_dot: (...,[i,j,k,w])
    """
    b = quat.shape[0]
    (q0, q1, q2, q3) = (quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3])
    G = torch.stack([q3, q2, -q1, -q0,
                     -q2, q3, q0, -q1,
                     q1, -q0, q3, -q2], dim=1).view((b, 3, 4))
    
    quat_dot = 0.5 * torch.transpose(G, 1, 2) @ omega.unsqueeze(-1)
    # Augment to maintain unit quaternion
    quat_err = torch.sum(quat**2, dim=-1) - 1
    quat_err_grad = 2 * quat
    quat_dot = quat_dot.squeeze(-1) - quat_err.unsqueeze(-1) * quat_err_grad
    return quat_dot



"""
Batched VTOL vehicle class for parallel RL training.
Implements PyTorch-based batched dynamics for 3-rotor VTOL with asymmetric motor response.
"""

import numpy as np
import torch
from torchdiffeq import odeint
import roma
from typing import Dict, List


def quat_dot_torch(quat, omega):
    """
    Parameters:
        quat: (...,[i,j,k,w])
        omega: angular velocity of body in body axes: (...,3)
    Returns:
        quat_dot: (...,[i,j,k,w])
    """
    b = quat.shape[0]
    (q0, q1, q2, q3) = (quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3])
    G = torch.stack([q3, q2, -q1, -q0,
                     -q2, q3, q0, -q1,
                     q1, -q0, q3, -q2], dim=1).view((b, 3, 4))
    
    quat_dot = 0.5 * torch.transpose(G, 1, 2) @ omega.unsqueeze(-1)
    # Augment to maintain unit quaternion
    quat_err = torch.sum(quat**2, dim=-1) - 1
    quat_err_grad = 2 * quat
    quat_dot = quat_dot.squeeze(-1) - quat_err.unsqueeze(-1) * quat_err_grad
    return quat_dot


class BatchedVTOLParams:
    """
    Container class for batched VTOL parameters.
    
    Parameters:
        vtol_params_list: list of dictionaries containing parameters for each VTOL
        num_vtols: number of VTOLs in the batch
        device: torch device (cpu or cuda)
    """
    def __init__(self, vtol_params_list: List[Dict], num_vtols: int, device):
        assert len(vtol_params_list) == num_vtols
        self.num_vtols = num_vtols
        self.device = device
        
        # Inertial parameters
        self.mass = torch.tensor([vp['mass'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        
        self.inertia = torch.tensor([[[vp['Ixx'], vp.get('Ixy', 0), vp.get('Ixz', 0)],
                                      [vp.get('Ixy', 0), vp['Iyy'], vp.get('Iyz', 0)],
                                      [vp.get('Ixz', 0), vp.get('Iyz', 0), vp['Izz']]] 
                                     for vp in vtol_params_list]).double().to(device)
        self.inv_inertia = torch.linalg.inv(self.inertia).double()
        
        # Frame drag parameters
        self.drag_matrix = torch.tensor([[[vp.get('c_Dx', 0), 0, 0],
                                          [0, vp.get('c_Dy', 0), 0],
                                          [0, 0, vp.get('c_Dz', 0)]] 
                                         for vp in vtol_params_list]).double().to(device)
        
        # Wing parameters
        self.S_wing = torch.tensor([vp['S_wing'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.b = torch.tensor([vp['b'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.c = torch.tensor([vp['c'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        
        # Aerodynamic coefficients
        self.C_L_0 = torch.tensor([vp['C_L_0'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.C_L_alpha = torch.tensor([vp['C_L_alpha'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.C_L_q = torch.tensor([vp['C_L_q'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.C_L_delta_e = torch.tensor([vp['C_L_delta_e'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        
        self.C_D_0 = torch.tensor([vp['C_D_0'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.C_m_0 = torch.tensor([vp['C_m_0'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.C_m_alpha = torch.tensor([vp['C_m_alpha'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.C_m_q = torch.tensor([vp['C_m_q'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.C_m_delta_e = torch.tensor([vp['C_m_delta_e'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        
        # Lateral coefficients
        self.C_Y_beta = torch.tensor([vp.get('C_Y_beta', 0) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.C_ell_beta = torch.tensor([vp.get('C_ell_beta', 0) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.C_n_beta = torch.tensor([vp.get('C_n_beta', 0) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        
        # Stall parameters
        self.M = torch.tensor([vp.get('M', 50.0) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.alpha0 = torch.tensor([vp.get('alpha0', np.deg2rad(15)) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        
        # Rotor parameters
        self.num_rotors = 3
        self.front_rotor_pos = torch.tensor([vp['front_rotor_pos'] for vp in vtol_params_list]).to(device).double()
        self.right_rotor_pos = torch.tensor([vp['right_rotor_pos'] for vp in vtol_params_list]).to(device).double()
        self.left_rotor_pos = torch.tensor([vp['left_rotor_pos'] for vp in vtol_params_list]).to(device).double()
        
        self.rotor_directions = torch.tensor([vp.get('rotor_directions', np.array([1, 1, 1])) 
                                             for vp in vtol_params_list]).to(device).double()
        
        # Rotor thrust/torque coefficients
        self.k_eta_front = torch.tensor([vp['k_eta_front'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.k_m_front = torch.tensor([vp['k_m_front'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.k_eta_rear = torch.tensor([vp['k_eta_rear'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.k_m_rear = torch.tensor([vp['k_m_rear'] for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        


        # Motor response windows - store as tensors for batched processing
        # We'll store the acceleration rates directly as tensors
        self.motor_accel_rates_up = []
        self.motor_accel_rates_down = []
        
        # Process motor response windows for each VTOL
        for vp in vtol_params_list:
            motor_windows = vp.get('motor_response_windows', {
                'up': [
                    [0.0, 0.6, 2.5],
                    [0.6, 0.8, 1.0],
                    [0.8, 1.0, 1.5],
                ],
                'down': [
                    [1.0, 0.8, 0.5],
                    [0.8, 0.6, 0.5],
                    [0.6, 0.0, 1.0],
                ]
            })
            
            rotor_speed_max = vp.get('rotor_speed_max', 2500)
            
            # Convert windows to acceleration rates (up)
            rates_up = []
            for window in motor_windows['up']:
                start_pct, end_pct, time = window
                delta_speed = (end_pct - start_pct) * rotor_speed_max
                rate = delta_speed / time
                rates_up.append([start_pct, end_pct, rate])
            
            # Convert windows to acceleration rates (down)
            rates_down = []
            for window in motor_windows['down']:
                start_pct, end_pct, time = window
                delta_speed = abs(start_pct - end_pct) * rotor_speed_max
                rate = delta_speed / time
                rates_down.append([start_pct, end_pct, rate])
            
            self.motor_accel_rates_up.append(rates_up)
            self.motor_accel_rates_down.append(rates_down)
        
        # Convert to tensors for efficient batch processing
        # Shape: (num_vtols, num_windows, 3) where 3 is [start_pct, end_pct, rate]
        max_windows_up = max(len(rates) for rates in self.motor_accel_rates_up)
        max_windows_down = max(len(rates) for rates in self.motor_accel_rates_down)
        
        self.motor_accel_rates_up_tensor = torch.zeros(num_vtols, max_windows_up, 3, device=device).double()
        self.motor_accel_rates_down_tensor = torch.zeros(num_vtols, max_windows_down, 3, device=device).double()
        
        for i in range(num_vtols):
            for j, window in enumerate(self.motor_accel_rates_up[i]):
                self.motor_accel_rates_up_tensor[i, j] = torch.tensor(window, device=device).double()
            for j, window in enumerate(self.motor_accel_rates_down[i]):
                self.motor_accel_rates_down_tensor[i, j] = torch.tensor(window, device=device).double()


        self.tau_m = torch.tensor([vp.get('tau_m', 0.01) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()

        self.k_servo = torch.tensor([vp.get('k_servo', 10.0) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.rotor_tilt_rate = torch.tensor([vp.get('rotor_tilt_rate', np.radians(10.0)) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()

        self.servo_min = torch.tensor([vp.get('servo_min', np.radians(0)) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.servo_max = torch.tensor([vp.get('servo_max', np.radians(90)) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        # Motor/servo parameters
        self.rotor_speed_min = torch.tensor([vp.get('rotor_speed_min', 0) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        self.rotor_speed_max = torch.tensor([vp.get('rotor_speed_max', 2500) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
                

        # Constants
        self.g = 9.81
        self.rho = torch.tensor([vp.get('rho', 1.2682) for vp in vtol_params_list]).unsqueeze(-1).to(device).double()
        
        self.weight = torch.zeros(num_vtols, 3, device=device).double()
        self.weight[:, -1] = -self.mass.squeeze(-1) * self.g

    # Update methods that require some additional computations.
    # These are useful for dynamically updating the parameters of this object, for example for domain randomization.
    def update_mass(self, idx, mass):
        """
        Update the mass and weight of the drone at index idx.
        """
        self.mass[idx] = mass
        self.weight[idx,-1] = -mass * self.g

    def update_thrust_and_rotor_params(self, idx, k_eta = None, k_m = None, rotor_pos = None):
        """
        Update k_eta, k_m, and rotor positions of the drone at index idx.
        Some parameters are optional, and if not provided, the current value is kept.
        """
        if k_eta is not None:
            self.k_eta[idx] = k_eta
        if k_m is not None:
            self.k_m[idx] = k_m
        k_idx = self.k_m[idx]/self.k_eta[idx]
        if rotor_pos is not None:
            assert 'r1' in rotor_pos.keys() and 'r2' in rotor_pos.keys() and 'r3' in rotor_pos.keys() and 'r4' in rotor_pos.keys()
            self.rotor_pos[idx] = dict(rotor_pos[k_idx])
            rotor_geometry = np.array([]).reshape(0, 3)
            for rotor in rotor_pos:
                r = rotor_pos[rotor]
                rotor_geometry = np.vstack([rotor_geometry, r])
            self.rotor_geometry[idx] = torch.from_numpy(np.array(rotor_geometry)).double().to(self.device)
            self.rotor_geometry_hat_maps[idx] = BatchedVTOL.hat_map(torch.from_numpy(rotor_geometry.squeeze())).double().to(self.device)

        self.f_to_TM[idx] = torch.from_numpy(np.vstack((np.ones((1,self.num_rotors)),
                                                                np.hstack([np.cross(self.rotor_pos[idx][key],
                                                                                    np.array([0,0,1])).reshape(-1,1)[0:2] for key in self.rotor_pos[idx]]),
                                                                (k_idx.cpu() * self.rotor_dir_np[idx]).reshape(1,-1)))).to(self.device)
        self.TM_to_f[idx] = torch.linalg.inv(self.f_to_TM[idx])

    def update_inertia(self, idx, Ixx=None, Iyy=None, Izz=None):
        """
        Update the inertia of the drone at index idx. Parameters with value None are not updated.
        """
        self.inertia[idx][0,0] = Ixx
        self.inertia[idx][1,1] = Iyy
        self.inertia[idx][2,2] = Izz
        self.inv_inertia[idx] = torch.linalg.inv(self.inertia[idx])

    def update_drag(self, idx, c_Dx=None, c_Dy=None, c_Dz=None, k_d=None, k_z=None):
        """
        Update various drag parameters of the drone at index idx. Parameters with value None are not updated.
        """
        if c_Dx is not None:
            self.drag_matrix[idx][0,0] = c_Dx
        if c_Dy is not None:
            self.drag_matrix[idx][1,1] = c_Dy
        if c_Dz is not None:
            self.drag_matrix[idx][2,2] = c_Dz
        if k_d is not None:
            self.rotor_drag_matrix[idx][0,0] = k_d
            self.rotor_drag_matrix[idx][1,1] = k_d
        if k_z is not None:
            self.rotor_drag_matrix[idx][2,2] = k_z

    def extract_geometry(self):
        """
        Extracts the geometry in self.rotors for efficient use later on in the computation of
        wrenches acting on the rigid body.
        The rotor_geometry is a tensor of shape (num_drones, n,3), where n is the number of rotors.
        Each row corresponds to the position vector of the rotor relative to the CoM.
        """

        geoms = []
        geom_hat_maps = []
        for i in range(self.num_drones):
            rotor_geometry = np.array([]).reshape(0, 3)
            for rotor in self.rotor_pos[i]:
                r = self.rotor_pos[i][rotor]
                rotor_geometry = np.vstack([rotor_geometry, r])
            geoms.append(rotor_geometry)
            geom_hat_maps.append(BatchedVTOL.hat_map(torch.from_numpy(rotor_geometry.squeeze())).numpy())
        self.rotor_geometry = torch.from_numpy(np.array(geoms)).to(self.device)
        self.rotor_geometry_hat_maps = torch.from_numpy(np.array(geom_hat_maps)).to(self.device)        


class BatchedVTOL:
    """
    Batched VTOL forward dynamics for parallel simulation.
    
    Parameters:
        batched_params: BatchedVTOLParams object
        num_vtols: number of VTOLs in batch
        initial_states: dict with batched initial states
        device: torch device
        control_abstraction: control mode
        aero: whether to include aerodynamics
        integrator: 'dopri5' or 'rk4'
    """
    def __init__(self,
                 batched_params: BatchedVTOLParams,
                 num_vtols: int,
                 initial_states: Dict,
                 device,
                 control_abstraction='cmd_motor_speeds_and_tilts',
                 aero=True,
                 integrator='dopri5'):
        
        assert initial_states['x'].device == device
        assert initial_states['x'].shape[0] == num_vtols
        assert batched_params.device == device
        
        self.num_vtols = num_vtols
        self.device = device
        self.params = batched_params
        self.initial_states = initial_states
        self.control_abstraction = control_abstraction
        self.aero = aero
        
        assert integrator in ['dopri5', 'rk4']
        self.integrator = integrator
    
    def step(self, state: Dict, control: Dict, t_step: float, idxs=None):
        """
        Integrate dynamics forward by t_step.
        
        Parameters:
            state: dict with keys ['x', 'v', 'q', 'w', 'wind', 'rotor_speeds', 'rotor_angles']
            control: dict with control commands
            t_step: integration time step
            idxs: indices of VTOLs to simulate (None = all)
        """
        if idxs is None:
            idxs = torch.arange(self.num_vtols, device=self.device)
        
        cmd_rotor_speeds, cmd_rotor_angles = self.get_cmd_motor_speeds_and_tilts(state, control, idxs)
        
        # Clip commands
        cmd_rotor_speeds = torch.clamp(cmd_rotor_speeds, 
                                       self.params.rotor_speed_min[idxs],
                                       self.params.rotor_speed_max[idxs])
        cmd_rotor_angles = torch.clamp(cmd_rotor_angles,
                                       self.params.servo_min[idxs],
                                       self.params.servo_max[idxs])
        
        # Get control surface deflections (default to 0 if not provided)
        elevator = control.get('elevator', torch.zeros(len(idxs), 1, device=self.device)).double()
        aileron = control.get('aileron', torch.zeros(len(idxs), 1, device=self.device)).double()
        rudder = control.get('rudder', torch.zeros(len(idxs), 1, device=self.device)).double()
        
        def s_dot_fn(t, s):
            return self._s_dot_fn(t, s, cmd_rotor_speeds, cmd_rotor_angles,
                                 elevator, aileron, rudder, idxs)
        
        s = self._pack_state(state, self.num_vtols, self.device)
        
        # Integrate
        sol = odeint(s_dot_fn, s[idxs], t=torch.tensor([0.0, t_step], device=self.device), 
                    method=self.integrator)
        s = sol[-1, :]
        
        state = self._unpack_state(s, idxs, self.num_vtols)
        
        # Re-normalize quaternion
        state['q'][idxs] = state['q'][idxs] / torch.norm(state['q'][idxs], dim=-1, keepdim=True)
        
        return state
    
    def _s_dot_fn(self, t, s, cmd_rotor_speeds, cmd_rotor_angles,
                  elevator, aileron, rudder, idxs):
        """Compute state derivative."""
        state = self._unpack_state(s, idxs, self.num_vtols)
        
        rotor_speeds = state['rotor_speeds'][idxs]
        rotor_angles = state['rotor_angles'][idxs]
        inertial_velocity = state['v'][idxs]
        wind_velocity = state['wind'][idxs]
        
        R = roma.unitquat_to_rotmat(state['q'][idxs]).double()
        

       # # Motor dynamics with asymmetric response
        rotor_accel = self._get_motor_acceleration_batched(rotor_speeds, cmd_rotor_speeds, idxs)



        # Rotor angle derivative (constant-rate tilt)
        angle_error = cmd_rotor_angles - rotor_angles
        rotor_angle_dot = np.sign(angle_error) * self.params.rotor_tilt_rate[idxs]
        # Stop exactly at the target (no overshoot)
        rotor_angle_dot[np.abs(angle_error) < 1e-3] = 0.0        
        

        # OLD CONTROL SCHEME 1st order Motor/servo dynamics
       # rotor_accel = (1 / self.params.tau_m[idxs]) * (cmd_rotor_speeds - rotor_speeds)
      #  rotor_angle_dot = self.params.k_servo[idxs] * (cmd_rotor_angles - rotor_angles)
        #########

        # Position derivative
        x_dot = state['v'][idxs]
        
        # Orientation derivative
        q_dot = quat_dot_torch(state['q'][idxs], state['w'][idxs])
        
        # Compute airspeed in body frame
        body_airspeed = R.transpose(1, 2) @ (inertial_velocity - wind_velocity).unsqueeze(-1)
        body_airspeed = body_airspeed.squeeze(-1)
        
        # Compute wrench
        FtotB, MtotB = self.compute_body_wrench(state['w'][idxs], rotor_speeds, rotor_angles,
                                                body_airspeed, elevator, aileron, rudder, idxs)
        
        # Rotate force to inertial frame
        Ftot = R @ FtotB.unsqueeze(-1)
        
        # Velocity derivative
        v_dot = (self.params.weight[idxs] + Ftot.squeeze(-1)) / self.params.mass[idxs]
        
        # Angular velocity derivative
        w = state['w'][idxs].double()
        w_hat = self.hat_map(w).permute(2, 0, 1)
        w_dot = self.params.inv_inertia[idxs] @ (
            MtotB - (w_hat.double() @ (self.params.inertia[idxs] @ w.unsqueeze(-1))).squeeze(-1)
        ).unsqueeze(-1)
        
        wind_dot = torch.zeros((len(idxs), 3), device=self.device).double()
        
        # Pack derivatives
        s_dot = torch.zeros((len(idxs), 21), device=self.device).double()
        s_dot[:, 0:3] = x_dot
        s_dot[:, 3:6] = v_dot
        s_dot[:, 6:10] = q_dot
        s_dot[:, 10:13] = w_dot.squeeze(-1)
        s_dot[:, 13:16] = wind_dot
        s_dot[:, 16:19] = rotor_accel
        s_dot[:, 19:21] = rotor_angle_dot
        
        return s_dot
    
    def _get_motor_acceleration_batched(self, current_speeds, target_speeds, idxs):
            """
            Get motor acceleration rates for batched speeds with asymmetric response.
            
            Parameters:
                current_speeds: (num_envs, 3) current rotor speeds
                target_speeds: (num_envs, 3) target rotor speeds
                idxs: indices of VTOLs being simulated
            
            Returns:
                accel_rates: (num_envs, 3) acceleration rates in rad/s²
            """
            num_envs = current_speeds.shape[0]
            num_rotors = current_speeds.shape[1]
            
            # Normalize speeds to [0, 1] range
            current_norm = current_speeds / self.params.rotor_speed_max[idxs]
            target_norm = target_speeds / self.params.rotor_speed_max[idxs]
            
            # Clamp to valid range
            current_norm = torch.clamp(current_norm, 0.0, 1.0)
            target_norm = torch.clamp(target_norm, 0.0, 1.0)
            
            # Initialize output
            accel_rates = torch.zeros_like(current_speeds)
            
            # Process each rotor
            for rotor_idx in range(num_rotors):
                curr = current_norm[:, rotor_idx]
                tgt = target_norm[:, rotor_idx]
                
                # Determine direction (spinning up or down)
                spinning_up = tgt > curr
                spinning_down = tgt < curr
                no_change = torch.abs(tgt - curr) < 1e-6
                
                # Process spinning up
                if spinning_up.any():
                    up_mask = spinning_up
                    rates_up = self._find_rates_in_windows(
                        curr[up_mask], 
                        self.params.motor_accel_rates_up_tensor[idxs[up_mask]],
                        spinning_up=True
                    )
                    accel_rates[up_mask, rotor_idx] = rates_up
                
                # Process spinning down
                if spinning_down.any():
                    down_mask = spinning_down
                    rates_down = self._find_rates_in_windows(
                        curr[down_mask],
                        self.params.motor_accel_rates_down_tensor[idxs[down_mask]],
                        spinning_up=False
                    )
                    accel_rates[down_mask, rotor_idx] = -rates_down  # Negative for deceleration
                
                # No change
                accel_rates[no_change, rotor_idx] = 0.0
            
            # Apply rate limiting to avoid overshooting
            rotor_errors = target_speeds - current_speeds
            accel_rates = torch.sign(rotor_errors) * torch.min(
                torch.abs(accel_rates),
                torch.abs(rotor_errors) * 10.0  # Slow down as we approach target
            )
            
            return accel_rates
        
    def _find_rates_in_windows(self, current_norm, window_tensor, spinning_up):
        """
        Find acceleration rates for given normalized speeds using window tensor.
            
        Parameters:
            current_norm: (N,) normalized current speeds [0, 1]
            window_tensor: (N, num_windows, 3) tensor of [start_pct, end_pct, rate]
            spinning_up: bool, True if spinning up, False if spinning down
            
        Returns:
            rates: (N,) acceleration rates
        """
        num_samples = current_norm.shape[0]
        num_windows = window_tensor.shape[1]
            
        # Default rate (fallback)
        rates = torch.ones_like(current_norm) * 1000.0
            
        # Check each window
        for w_idx in range(num_windows):
            start_pct = window_tensor[:, w_idx, 0]
            end_pct = window_tensor[:, w_idx, 1]
            window_rate = window_tensor[:, w_idx, 2]
                
            if spinning_up:
                # For spinning up: current should be in [start, end)
                in_window = (current_norm >= start_pct) & (current_norm < end_pct)
            else:
                # For spinning down: current should be in (end, start]
                in_window = (current_norm > end_pct) & (current_norm <= start_pct)
                
            # Update rates for samples in this window
            rates = torch.where(in_window, window_rate, rates)
            
        return rates    
    
    def compute_body_wrench(self, body_rates, rotor_speeds, rotor_angles, 
                           body_airspeed, elevator, aileron, rudder, idxs):
        """Compute forces and moments in body frame."""


        assert (body_rates.shape[0] == rotor_speeds.shape[0])
        assert (body_rates.shape[0] == body_airspeed.shape[0])

        num_vtols = body_rates.shape[0]
        FtotB = torch.zeros(num_vtols, 3, device=self.device).double()
        MtotB = torch.zeros(num_vtols, 3, device=self.device).double()
        
        # Compute airspeed and angles
        Va = torch.norm(body_airspeed, dim=-1, keepdim=True)
        ur = body_airspeed[:, 0:1]
        vr = body_airspeed[:, 1:2]
        wr = body_airspeed[:, 2:3]
        
        alpha = torch.where(ur == 0, 
                           torch.sign(wr) * np.pi/2,
                           torch.atan(wr / ur))
        beta = torch.where(Va == 0,
                          torch.sign(vr) * np.pi/2,
                          torch.asin(vr / Va))
        

        
        # --- Rotor forces ---
        # Front rotor (fixed, pointing up)
        front_speed = rotor_speeds[:, 0:1]                 # (num_env,1)

        T_front = (self.params.k_eta_front[idxs] * front_speed**2).squeeze(-1)   # (num_env,)
        Q_front = (self.params.k_m_front[idxs] * front_speed**2).squeeze(-1)     # (num_env,)

        # Build F_front (num_env,3)
        F_front = torch.stack([
            torch.zeros_like(T_front),
            torch.zeros_like(T_front),
            T_front
        ], dim=-1)                                         # (num_env,3)

        # Reaction torque
        M_front = (self.params.rotor_directions[idxs, 0] * Q_front).unsqueeze(-1) * torch.tensor([0., 0., 1.], device=self.device).double()       # (num_env,3)

        # Fix rotor pos shape (squeeze extra dimension)
        pos = self.params.front_rotor_pos[idxs].squeeze(-1)                       # (num_env,3)

        # Add moment from thrust
        M_front += torch.cross(pos, F_front, dim=-1)

        FtotB += F_front
        MtotB += M_front


        # --- Right rotor (tiltable) ---
        right_speed = rotor_speeds[:, 1:2]                     # (num_env,1)
        right_angle = rotor_angles[:, 0:1]                     # (num_env,1)

        # Compute thrusts with proper shapes
        T_right = (self.params.k_eta_rear[idxs] * right_speed**2).squeeze(-1)  # (num_env,)
        Q_right = (self.params.k_m_rear[idxs] * right_speed**2).squeeze(-1)    # (num_env,)

        # Unit vector along thrust direction (tilted rotor)
        # angle=0 → [0,0,1] (vertical up)
        # angle=π/2 → [1,0,0] (horizontal forward)        
        u_right = torch.stack([
            torch.sin(right_angle.squeeze(-1)),                 # (num_env,)
            torch.zeros_like(right_angle.squeeze(-1)),         # (num_env,)
            torch.cos(right_angle.squeeze(-1))                 # (num_env,)
        ], dim=-1)                                            # (num_env,3)

        # Forces
        F_right = T_right.unsqueeze(-1) * u_right             # (num_env,3)

        # Moments
        M_right = (self.params.rotor_directions[idxs, 1] * Q_right).unsqueeze(-1) * u_right  # (num_env,3)

        # Fix rotor pos shape before cross
        pos_right = self.params.right_rotor_pos[idxs].squeeze(-1)   # (num_env,3)

        # Add moment from rotor thrust
        M_right += torch.cross(pos_right, F_right, dim=-1)

        # Add to totals
        FtotB += F_right
        MtotB += M_right


        # --- Left rotor (tiltable) ---
        left_speed = rotor_speeds[:, 2:3]                     # (num_env,1)
        left_angle = rotor_angles[:, 1:2]                     # (num_env,1)

        # Compute thrusts with proper shapes
        T_left = (self.params.k_eta_rear[idxs] * left_speed**2).squeeze(-1)  # (num_env,)
        Q_left = (self.params.k_m_rear[idxs] * left_speed**2).squeeze(-1)    # (num_env,)

        # Unit vector along thrust direction (tilted rotor)
        u_left = torch.stack([
            torch.sin(left_angle.squeeze(-1)),                 # (num_env,)
            torch.zeros_like(left_angle.squeeze(-1)),         # (num_env,)
            torch.cos(left_angle.squeeze(-1))                 # (num_env,)
        ], dim=-1)                                            # (num_env,3)

        # Forces
        F_left = T_left.unsqueeze(-1) * u_left             # (num_env,3)

        # Moments
        M_left = (self.params.rotor_directions[idxs, 2] * Q_left).unsqueeze(-1) * u_left  # (num_env,3)

        # Fix rotor pos shape before cross
        pos_left = self.params.left_rotor_pos[idxs].squeeze(-1)   # (num_env,3)

        # Add moment from rotor thrust
        M_left += torch.cross(pos_left, F_left, dim=-1)

        # Add to totals
        FtotB += F_left
        MtotB += M_left
        
        
        # --- Aerodynamics ---
        if self.aero:
#            qbar = 0.5 * self.params.rho[idxs] * Va**2
#            qbar = torch.clamp(qbar, max=1000.0)  # Safety limit
#            
#            ca = torch.cos(alpha)
#            sa = torch.sin(alpha)
            
#            # Non-dimensionalized rates
#            p_nd = torch.clamp(body_rates[:, 0:1] * self.params.b[idxs] / (2 * Va + 1e-6), -10, 10)
#            q_nd = torch.clamp(body_rates[:, 1:2] * self.params.c[idxs] / (2 * Va + 1e-6), -10, 10)
#            r_nd = torch.clamp(body_rates[:, 2:3] * self.params.b[idxs] / (2 * Va + 1e-6), -10, 10)
            
#            # Stall model
#            tmp1 = torch.exp(-self.params.M[idxs] * (alpha - self.params.alpha0[idxs]))
#            tmp2 = torch.exp(self.params.M[idxs] * (alpha + self.params.alpha0[idxs]))
#            sigma = (1 + tmp1 + tmp2) / ((1 + tmp1) * (1 + tmp2))
            
#            CL = (1 - sigma) * (self.params.C_L_0[idxs] + self.params.C_L_alpha[idxs] * alpha) + \
#                 sigma * 2 * torch.sign(alpha) * sa**2 * ca
#            CL += self.params.C_L_q[idxs] * q_nd + self.params.C_L_delta_e[idxs] * elevator
#            
#            CD = (1 - sigma) * self.params.C_D_0[idxs] + sigma * 2 * torch.sign(alpha) * sa**2
            
#            F_lift = qbar * self.params.S_wing[idxs] * CL
#            F_drag = qbar * self.params.S_wing[idxs] * CD
            
#            fx_aero = -ca * F_drag + sa * F_lift
#            fz_aero = -sa * F_drag + ca * F_lift
#            fy_aero = qbar * self.params.S_wing[idxs] * self.params.C_Y_beta[idxs] * beta
            
#            FtotB += torch.cat([fx_aero, fy_aero, fz_aero], dim=-1)
            
#            # Aerodynamic moments
#            My_aero = qbar * self.params.S_wing[idxs] * self.params.c[idxs] * \
#                     (self.params.C_m_0[idxs] + self.params.C_m_alpha[idxs] * alpha + \
#                      self.params.C_m_q[idxs] * q_nd + self.params.C_m_delta_e[idxs] * elevator)
            
#            MtotB[:, 1:2] += My_aero
            
            # Parasitic drag
            D_parasitic = -torch.norm(body_airspeed, dim=-1, keepdim=True) * \
                         (self.params.drag_matrix[idxs] @ body_airspeed.unsqueeze(-1)).squeeze(-1)
            FtotB += D_parasitic
        
        return FtotB, MtotB
    
    def get_cmd_motor_speeds_and_tilts(self, state, control, idxs):
        """Extract motor speeds and tilt angles from control dict."""
        if self.control_abstraction == 'cmd_motor_speeds_and_tilts':
            cmd_rotor_speeds = control['cmd_motor_speeds'][idxs]
            cmd_rotor_angles = control['cmd_rotor_angles'][idxs]
        elif self.control_abstraction == 'cmd_motor_thrusts_and_tilts':
            thrusts = control['cmd_motor_thrusts'][idxs]
            cmd_rotor_speeds = torch.zeros_like(thrusts)
            cmd_rotor_speeds[:, 0:1] = torch.sqrt(torch.abs(thrusts[:, 0:1]) / self.params.k_eta_front[idxs]) * torch.sign(thrusts[:, 0:1])
            cmd_rotor_speeds[:, 1:2] = torch.sqrt(torch.abs(thrusts[:, 1:2]) / self.params.k_eta_rear[idxs]) * torch.sign(thrusts[:, 1:2])
            cmd_rotor_speeds[:, 2:3] = torch.sqrt(torch.abs(thrusts[:, 2:3]) / self.params.k_eta_rear[idxs]) * torch.sign(thrusts[:, 2:3])
            cmd_rotor_angles = control['cmd_rotor_angles'][idxs]
        else:
            raise ValueError(f"Control abstraction '{self.control_abstraction}' not implemented")
        
        return cmd_rotor_speeds, cmd_rotor_angles
    
    @staticmethod
    def hat_map(s):
        """Skew-symmetric matrix from vector (batched)."""
        device = s.device
        if len(s.shape) > 1:
            s = s.unsqueeze(-1)
            hat = torch.cat([torch.zeros(s.shape[0], 1, device=device), -s[:, 2], s[:, 1],
                            s[:, 2], torch.zeros(s.shape[0], 1, device=device), -s[:, 0],
                            -s[:, 1], s[:, 0], torch.zeros(s.shape[0], 1, device=device)], 
                           dim=0).view(3, 3, s.shape[0]).double()
            return hat
        else:
            return torch.tensor([[0, -s[2], s[1]],
                               [s[2], 0, -s[0]],
                               [-s[1], s[0], 0]], device=device).double()
    
    @classmethod
    def _pack_state(cls, state, num_vtols, device):
        """Convert state dict to vector."""
        s = torch.zeros(num_vtols, 21, device=device).double()
        s[:, 0:3] = state['x']
        s[:, 3:6] = state['v']
        s[:, 6:10] = state['q']
        s[:, 10:13] = state['w']
        s[:, 13:16] = state['wind']
        s[:, 16:19] = state['rotor_speeds']
        s[:, 19:21] = state['rotor_angles']
        return s
    
    @classmethod
    def _unpack_state(cls, s, idxs, num_vtols):
        """Convert vector to state dict."""
        device = s.device
        state = {
            'x': torch.full((num_vtols, 3), float('nan'), device=device).double(),
            'v': torch.full((num_vtols, 3), float('nan'), device=device).double(),
            'q': torch.full((num_vtols, 4), float('nan'), device=device).double(),
            'w': torch.full((num_vtols, 3), float('nan'), device=device).double(),
            'wind': torch.full((num_vtols, 3), float('nan'), device=device).double(),
            'rotor_speeds': torch.full((num_vtols, 3), float('nan'), device=device).double(),
            'rotor_angles': torch.full((num_vtols, 2), float('nan'), device=device).double()
        }
        state['q'][..., -1] = 1  # Valid quaternion
        state['x'][idxs] = s[:, 0:3]
        state['v'][idxs] = s[:, 3:6]
        state['q'][idxs] = s[:, 6:10]
        state['w'][idxs] = s[:, 10:13]
        state['wind'][idxs] = s[:, 13:16]
        state['rotor_speeds'][idxs] = s[:, 16:19]
        state['rotor_angles'][idxs] = s[:, 19:21]
        return state
    
