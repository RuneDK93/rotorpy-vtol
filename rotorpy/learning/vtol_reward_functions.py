from scipy.spatial.transform import Rotation
import torch

import gymnasium as gym
from gymnasium import spaces

import math

import numpy as np

def vec_navigation_reward(observation, action, goal_position=None, 
                         weights={'dist': 0.5, 'v_forward': 0.5, 'v_lateral': 0.5, 
                                 'w': 0.1, 'u': 1e-5, 'goal_bonus': 100.0}):
    """
    Rewards navigation from point A to point B with emphasis on forward flight.
    
    Args:
        observation: [x(3), v(3), q(4), w(3), rotor_angles(2)] shape (num_envs, 15)
        action: control actions shape (num_envs, 5)
        goal_position: target position shape (num_envs, 3) or (3,)
        weights: reward component weights
    
    Returns:
        rewards: shape (num_envs,)
    """
    if goal_position is None:
        # Default goal if none specified (you should pass this from env)
        goal_position = np.array([20.0, 0.0, 0.0])
    
    # Ensure goal_position broadcasts correctly
    if goal_position.ndim == 1:
        goal_position = goal_position[np.newaxis, :]  # (1, 3)
    
    # Extract state components
    position = observation[..., 0:3]      # (num_envs, 3)
    velocity = observation[..., 3:6]      # (num_envs, 3)
    quaternion = observation[..., 6:10]   # (num_envs, 4)
    ang_rates = observation[..., 10:13]   # (num_envs, 3)
    
    # 1. Distance to goal reward (negative distance)
    dist_to_goal = np.linalg.norm(position - goal_position, axis=-1)  # (num_envs,)
    dist_reward = -weights['dist'] * dist_to_goal
    
    # 2. Velocity toward goal reward
    # Compute direction to goal
    direction_to_goal = goal_position - position  # (num_envs, 3)
    dist_to_goal_safe = np.maximum(dist_to_goal, 1e-6)[:, np.newaxis]  # Avoid div by zero
    direction_to_goal_normalized = direction_to_goal / dist_to_goal_safe
    
    # Reward velocity component toward goal
    v_toward_goal = np.sum(velocity * direction_to_goal_normalized, axis=-1)  # (num_envs,)
    v_forward_reward = weights['v_forward'] * np.maximum(v_toward_goal, 0)  # Only reward positive
    
    # Penalize lateral velocity (perpendicular to goal direction)
    v_lateral = np.linalg.norm(velocity, axis=-1) - np.abs(v_toward_goal)
    v_lateral_penalty = -weights['v_lateral'] * v_lateral
    
    # 3. Angular rate penalty (keep it stable)
    ang_rate_penalty = -weights['w'] * np.linalg.norm(ang_rates, axis=-1)
    
    # 4. Control effort penalty
    action_penalty = -weights['u'] * np.linalg.norm(action, axis=-1)
    
    # 5. Goal reached bonus (within 1m of goal)
    goal_reached = (dist_to_goal < 1.0).astype(np.float32)
    goal_bonus = weights['goal_bonus'] * goal_reached
    
    # 6. Survival reward (encourage staying in air)
    survival_reward = 1.0
    
    # Total reward
    total_reward = (dist_reward + v_forward_reward + v_lateral_penalty + 
                   ang_rate_penalty + action_penalty + goal_bonus + survival_reward)
    
    print('dist_reward:', sum(dist_reward))
    print('v_forward_reward:', sum(v_forward_reward))
    print('v_lateral_penalty:', sum(v_lateral_penalty))
    print('ang_rate_penalty:', sum(ang_rate_penalty))
    print('action_penalty:', sum(action_penalty))
    print('goal_bonus:', sum(goal_bonus))    

    
    return total_reward


def vec_progressive_navigation_reward(observation, action, goal_position=None,
                                     prev_dist=None,
                                     weights={'progress': 5.0, 'speed': 0.0, 'efficiency': 0.0,
                                             'w': 0.5, 'u': 0, 'goal_bonus': 100.0}):
    """
    Alternative reward focusing on progress toward goal (distance reduction).
    This encourages faster convergence by rewarding improvement.
    
    Args:
        observation: state observation
        action: control actions
        goal_position: target position
        prev_dist: previous distance to goal (must be tracked by environment)
        weights: reward weights
    """
    if goal_position is None:
        goal_position = np.array([20.0, 0.0, 0.0])
    
    if goal_position.ndim == 1:
        goal_position = goal_position[np.newaxis, :]
    
    position = observation[..., 0:3]
    velocity = observation[..., 3:6]
    ang_rates = observation[..., 10:13]
    
    # Current distance to goal
    dist_to_goal = np.linalg.norm(position - goal_position, axis=-1)
    
    # Progress reward (reduction in distance)
    if prev_dist is not None:
        progress = prev_dist - dist_to_goal  # Positive if getting closer
        progress_reward = weights['progress'] * progress
    else:
        progress_reward = 0.0
    
    # Speed reward (encourage fast movement)
    speed = np.linalg.norm(velocity, axis=-1)
    speed_reward = weights['speed'] * speed * (dist_to_goal > 1.0)  # Only when far from goal
    
    # Efficiency reward (penalize unnecessary movement when close)
    close_to_goal = (dist_to_goal < 2.0).astype(np.float32)
    efficiency_penalty = -weights['efficiency'] * speed * close_to_goal
    
    # Stability penalties
    ang_rate_penalty = -weights['w'] * np.linalg.norm(ang_rates, axis=-1)
    action_penalty = -weights['u'] * np.linalg.norm(action, axis=-1)
    
    # Goal bonus
    goal_reached = (dist_to_goal < 1.0).astype(np.float32)
    goal_bonus = weights['goal_bonus'] * goal_reached
    
    total_reward = (progress_reward + speed_reward + efficiency_penalty + 
                   ang_rate_penalty + action_penalty + goal_bonus + 1.0)
    
   # print('progress_reward:', sum(progress_reward))
    #print('speed_reward:', sum(speed_reward))
    #print('efficiency_penalty:', sum(efficiency_penalty))
   # print('ang_rate_penalty:', sum(ang_rate_penalty))
    #print('action_penalty:', sum(action_penalty))
   # print('goal_bonus:', sum(goal_bonus))
    return total_reward