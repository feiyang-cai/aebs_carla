from gym.envs.registration import register
from carla_aebs_gym_env import CarlaAEBSEnv
from utils.env_wrapper import ResizeObservation, NormalizeObservation


def advanced_emergency_braking_system_env():
    env = NormalizeObservation(CarlaAEBSEnv(disable_rendering=True))
    return env

def advanced_emergency_braking_system_env_with_rendering():
    env = NormalizeObservation(CarlaAEBSEnv(disable_rendering=False, image_observation=False, use_scenic=False))
    return env

def vision_advanced_emergency_braking_system_env():
    env = ResizeObservation(CarlaAEBSEnv(disable_rendering=False, image_observation=True, use_scenic=False), shape=(64, 64))
    return env


register(
    'AdvancedEmergencyBrakingSystem-v0',
    entry_point='registration:advanced_emergency_braking_system_env',
    max_episode_steps=300,
)

register(
    'AdvancedEmergencyBrakingSystemWithRendering-v0',
    entry_point='registration:advanced_emergency_braking_system_env_with_rendering',
    max_episode_steps=300,
)

register(
    'VisionAdvancedEmergencyBrakingSystem-v0',
    entry_point='registration:vision_advanced_emergency_braking_system_env',
    max_episode_steps=300,
)