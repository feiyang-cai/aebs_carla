import gym
import registration as registration
import numpy as np
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, StopTrainingOnRewardThreshold, EvalCallback
try:
    env = gym.make('AdvancedEmergencyBrakingSystem-v0')
    action_noise = OrnsteinUhlenbeckActionNoise(mean=np.ones(1)*0.2, sigma=0.4 * np.ones(1))
    model = DDPG("MlpPolicy", env, action_noise=action_noise, verbose=1, train_freq=(5, "step"), device="cuda:1")
    callback_on_best = StopTrainingOnRewardThreshold(reward_threshold=0.0, verbose=1)
    eval_callback = EvalCallback(env, callback_on_new_best=callback_on_best,
                                 best_model_save_path='./logs/', log_path='./logs/',
                                 eval_freq=2000, n_eval_episodes=20, deterministic=True, render=False, verbose=2)
    checkpoint_callbak = CheckpointCallback(save_freq=10000, save_vecnormalize=True, save_path='./logs/', name_prefix='ddpg_carla_seed_533', verbose=2)
    callback = CallbackList([checkpoint_callbak, eval_callback])
    model.learn(total_timesteps=100000,
                log_interval=10,
                callback=callback)

    
    env.close()
except Exception as e:
    print("Exception: ", e)
    env.close()
