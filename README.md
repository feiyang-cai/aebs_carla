# CARLA AEBS — RL Braking Controller

Train a reinforcement-learning (RL) controller so the ego vehicle stops before a stationary obstacle. The agent uses **distance** and **velocity** to learn an Advanced Emergency Braking System (AEBS) in [CARLA](https://carla.org/) 0.9.13.

---

## 1. Simulator setup (CARLA 0.9.13)

1. **Download** [CARLA 0.9.13](https://github.com/carla-simulator/carla/releases/tag/0.9.13) (e.g. the Linux release).
2. **Extract** the archive to a directory (e.g. `~/Downloads/CARLA_0.9.13`).
3. **Set environment variables** in `~/.bashrc`. Set `CARLA_ROOT` to your CARLA install directory (e.g. `$HOME/Downloads/CARLA_0.9.13`), then:

   ```bash
   export CARLA_ROOT="$HOME/Downloads/CARLA_0.9.13"   # or wherever you extracted CARLA
   export CARLA_SERVER="$CARLA_ROOT/CarlaUE4.sh"
   export PYTHONPATH="$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.13-py3.7-linux-x86_64.egg:$PYTHONPATH"
   ```

   Then run `source ~/.bashrc` or open a new terminal.

4. **Conda environment** (optional but recommended):

   ```bash
   conda env create -f environment.yml
   conda activate aebs
   ```

   Install the CARLA Python API and any other project-specific deps (e.g. Scenic) as needed for your setup.

---

## 2. Environment behavior

The gym env **resets the ego vehicle** with random initial conditions:

- **Distance to obstacle:** sampled uniformly in **[45 m, 60 m]**.
- **Ego speed:** sampled uniformly in **[10 m/s, 25 m/s]**.

The agent observes (normalized) distance and velocity and outputs a braking action. The goal is to **stop the car before the obstacle** (no collision, comfortable stopping distance).

---

## 3. Training an RL controller

We use **DDPG** with a simple **MLP policy** (Stable-Baselines3):

```bash
python ddpg.py
```

This will:

- Train in the headless CARLA AEBS env.
- Use Ornstein–Uhlenbeck action noise.
- Save checkpoints and the best model under `./logs/` (e.g. `best_model.zip` when evaluation reward reaches the threshold).

A **pre-trained controller** is provided in `./logs/` (e.g. `best_model.zip`) so you can run evaluation without training first.

---

## 4. Evaluating the braking system

Run the trained DDPG policy with:

```bash
python evaluate_ddpg.py [options]
```

**Three run modes:**

| Mode | Description |
|------|-------------|
| **`headless`** (default) | No rendering. Only logs step, distance, velocity, and action to the console. Fastest. |
| **`pygame_window`** | Same logging plus a **pygame window** showing the scene via `env.render()`. |
| **`rgb_array`** | Same logging plus **RGB frames** returned from `env.render(mode="rgb_array")` (e.g. for recording or offline analysis). |

**Examples:**

```bash
# Headless (default), 1 episode
python evaluate_ddpg.py

# Show pygame window, 3 episodes
python evaluate_ddpg.py --mode pygame_window --episodes 3

# Get RGB arrays (e.g. for saving videos)
python evaluate_ddpg.py --mode rgb_array --episodes 1

# Use a specific GPU
python evaluate_ddpg.py --device cuda:1
```

The script loads the policy from `./logs/best_model.zip` by default. Ensure that file exists (from training or from the included trained controller in `./logs/`).
