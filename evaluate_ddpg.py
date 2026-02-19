import argparse
import gym
import registration as registration
import numpy as np
from stable_baselines3 import DDPG

# Run modes:
#   headless       - no rendering; only log step, distance, velocity, action
#   pygame_window  - same logging + pygame window via env.render()
#   rgb_array      - same logging + return rgb_array via env.render(mode="rgb_array")
RUN_MODES = ("headless", "pygame_window", "rgb_array")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DDPG on CARLA AEBS env")
    parser.add_argument(
        "--mode",
        type=str,
        choices=RUN_MODES,
        default="headless",
        help="headless: no render; pygame_window: show window; rgb_array: return rgb frames",
    )
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to evaluate")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device for the model (e.g. cuda:0, cuda:1)")
    return parser.parse_args()


env = None
try:
    args = parse_args()

    if args.mode == "headless":
        env = gym.make("AdvancedEmergencyBrakingSystem-v0")
    else:
        env = gym.make("AdvancedEmergencyBrakingSystemWithRendering-v0")

    model = DDPG.load("./logs/best_model.zip", env=env, device=args.device)

    for episode in range(args.episodes):
        obs = env.reset()
        count = 0
        while True:
            action, _states = model.predict(obs, deterministic=True)
            action = np.clip(action, env.action_space.low, env.action_space.high)
            obs, rewards, dones, info = env.step(action)

            # Always log step, distance, velocity, action (all modes)
            print(f"Step: {count}, Distance: {obs[0]*60.0:.4f}, Velocity: {obs[1]*30.0:.4f}, Action: {action[0]:.4f}")

            if args.mode == "pygame_window":
                env.render()
            elif args.mode == "rgb_array":
                rgb_array = env.render(mode="rgb_array")  # (H, W, 3); use or save as needed

            count += 1
            if dones:
                break
        print("---------------------------")
except (KeyboardInterrupt, Exception) as e:
    print(f"Stopped: {e}")
finally:
    if env is not None:
        env.close()