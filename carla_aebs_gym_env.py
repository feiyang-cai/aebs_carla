import gym
import numpy as np
from gym import spaces
from gym.error import DependencyNotInstalled
import carla
from carla import Transform, Location, Rotation
import math
import os
from utils.server_manager import ServerManagerBinary
import queue
import time

import matplotlib.pyplot as plt

class CarlaAEBSEnv(gym.Env):

    metadata = {"render.modes": ["human", "rgb_array"],
                "render_fps": 30}

    def __init__(self, disable_rendering=True, image_observation=False, use_scenic=False):
        super().__init__()
        
        # gym setting
        if disable_rendering and image_observation:
            disable_rendering = False
            Warning("Image observation is enabled, switching rendering on.")
        self.disable_rendering = disable_rendering
        self.image_observation = image_observation

        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        if not image_observation:
            self.observation_space = spaces.Box(low = np.array([0.0, 0.0], dtype=np.float32),
                                                high=np.array([60.0, 30.0], dtype=np.float32), dtype=np.float32)

        self.screen_width = 800
        self.screen_height = 600
        if image_observation:
            self.observation_space = spaces.Dict({
                'velocity': spaces.Box(low=0.0, high=30.0, shape=(1,), dtype=np.float32),
                'distance': spaces.Box(low=0.0, high=60.0, shape=(1,), dtype=np.float32),
            })
            self.observation_space['image'] = spaces.Box(low=0,
                                                         high=255,
                                                         shape=(self.screen_height, self.screen_width, 3),
                                                         dtype=np.uint8)

        # carla setting

        ## carla server
        self.carla_server = ServerManagerBinary({'CARLA_SERVER': os.environ["CARLA_SERVER"]})
        self.carla_server.reset()
        self.carla_server.wait_until_ready()

        ## default host and port
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(10.0)
        print("Client connected to server")

        ## load town 01
        self.world = self.client.load_world('Town01')

        ## set synchronous mode
        settings = self.world.get_settings()
        settings.fixed_delta_seconds = 0.05
        settings.synchronous_mode = True
        settings.substepping = True
        self.world.apply_settings(settings)

        self.world.set_weather(carla.WeatherParameters.CloudyNoon)

        self.bp_library = self.world.get_blueprint_library()
        self.actors = []
        self.action_sleep = 0.001
        self.screen = None
        self.clock = None
        self.use_scenic = use_scenic
        if self.use_scenic:
            import scenic
            import scenic.simulators.carla.utils.utils as utils
            self.scenario_file = "./utils/scenarios.scenic"

        # this should be measured before the simulation starts
        # fixed for ego vehicle -- cybertruck, and the obstacle -- audi.a2
        self.extending_offset = 4.989461421966553

    def compute_reward(self, distance, collision):
        if collision is not None:
            reward = -200.0 - math.sqrt(collision.x**2 + collision.y**2 + collision.z**2)/100.0
            info = {'is_collision': True, 'is_stop': True}
            print(f"Collision! Reward: {reward}")
        else:
            too_far_reward = -((distance-3.0)/120.0*400+30) * (distance>3.0) 
            too_close_reward = -(40.0)*(distance<1.0)
            reward = too_far_reward + too_close_reward
            info = {'is_collision': False, 'is_stop': True}
            print(f"Distance: {distance}, Reward: {reward}")
        
        return info, reward

    def generate_vehicles_position(self, distance):
        if not self.use_scenic:
            obstacle_pos = np.random.uniform(distance+6, 320.0).item() # +1 in order to prevent the collision error due to large vehicle
            obstacle_spawn_point = Transform(Location(x=392.1, y=obstacle_pos, z=0.00),
                                             Rotation(pitch=0.0, yaw=90.0, roll=0.0))
            ego_pos = obstacle_pos - distance.item() - self.extending_offset
            ego_spawn_point = Transform(Location(x=392.1, y=ego_pos, z=0.04),
                                        Rotation(pitch=0.0, yaw=90.0, roll=0.0))
        
        else:
            line = 'distance = {}'.format(-(distance.item() + self.extending_offset))
            with open(self.scenario_file, 'r') as f:
                lines = f.readlines()
            with open(self.scenario_file, 'w') as f:
                lines[0] = line + '\n'
                f.writelines(lines)

            scenario = scenic.scenarioFromFile(self.scenario_file)
            scene, _ = scenario.generate()

            ego_object = scene.objects[0]
            loc = utils.scenicToCarlaLocation(ego_object.position, world=self.world, blueprint=ego_object.blueprint)
            loc = carla.Location(x=loc.x, y=loc.y, z=0.04)
            rot = utils.scenicToCarlaRotation(ego_object.heading)
            ego_spawn_point = Transform(loc, rot)

            obstacle_object = scene.objects[1]
            loc = utils.scenicToCarlaLocation(obstacle_object.position, world=self.world, blueprint=obstacle_object.blueprint)
            loc = carla.Location(x=loc.x, y=loc.y, z=0.00)
            rot = utils.scenicToCarlaRotation(obstacle_object.heading)
            obstacle_spawn_point = Transform(loc, rot)
            
        return ego_spawn_point, obstacle_spawn_point
    
    def spawn_ego_vehicle(self, spawn_point):
        ego_bp = self.bp_library.filter('vehicle.tesla.cybertruck')[0]
        self.ego_vehicle = self.world.try_spawn_actor(ego_bp, spawn_point)
        #yaw = spawn_point.rotation.yaw
        #v_x = velocity.item() * math.cos(yaw)
        #v_y = velocity.item() * math.sin(yaw)
        #self.ego_vehicle.set_target_velocity(carla.Vector3D(x=v_x, y=v_y, z=0))
        self.actors.append(self.ego_vehicle)
    
    def set_ego_vehicle_velocity(self, velocity):
        heading_direction = self.ego_vehicle.get_transform().get_forward_vector()
        #yaw = self.obstacle_vehicle.get_transform().rotation.yaw
        #v_x = velocity.item() * math.cos(heading_direction)
        #v_y = velocity.item() * math.sin(heading_direction)
        velocity = velocity.item() * heading_direction
        self.ego_vehicle.set_target_velocity(velocity)

        #self.ego_vehicle.set_target_velocity(carla.Vector3D(x=v_x, y=v_y, z=0))

    def spawn_obstacle_vehicle(self, spawn_point):
        obstacle_bp = self.bp_library.filter('vehicle.audi.a2')[0]
        self.obstacle_vehicle = self.world.try_spawn_actor(obstacle_bp, spawn_point)
        self.actors.append(self.obstacle_vehicle)

    def setup_sensors(self):
        self._queues = []

        def make_queue(register_event):
            q = queue.Queue()
            register_event(q.put)
            self._queues.append(q)
        
        make_queue(self.world.on_tick)
        
        # the camera will be disabled when it is not needed
        if not self.disable_rendering:
            camera_bp = self.bp_library.find('sensor.camera.rgb')
            camera_bp.set_attribute('image_size_x', '800')
            camera_bp.set_attribute('image_size_y', '600')
            camera_bp.set_attribute('fov', '100')
            self.camera = self.world.try_spawn_actor(
                            camera_bp,
                            #Transform(Location(x=0.8,y=0.0,z=1.7), Rotation(yaw=0.0)), 
                            Transform(Location(x=1.8,y=0.0,z=2.2), Rotation(yaw=0.0)), 
                            attach_to=self.ego_vehicle)
            self.actors.append(self.camera)
            make_queue(self.camera.listen)
        

        collision_bp = self.bp_library.find('sensor.other.collision')
        self.collision = self.world.try_spawn_actor(
                        collision_bp,
                        Transform(),
                        attach_to=self.ego_vehicle)
        self.actors.append(self.collision)
        self.collision_queue = queue.Queue()
        self.collision.listen(self.collision_queue.put)

    def _retrieve_data(self, sensor_queue, timeout):
        while True:
            data = sensor_queue.get(timeout=timeout)
            if data.frame == self.frame:
                return data

    def tick(self, timeout):
        time.sleep(self.action_sleep)
        self.frame = self.world.tick()
        data = [self._retrieve_data(q, timeout) for q in self._queues]
        assert all(x.frame == self.frame for x in data)
        return data
    
    def step(self, action):
        # call carla api to run one step
        #action_diff = abs(action.item() - self.action_state)
        self.action_state = action.item()
        #print(self.action_state)
        #self.action_state = 0.2*action.item() + self.action_state
        self.action_state = np.clip(self.action_state, 0.0, 1.0)
        control = carla.VehicleControl(throttle=0.0, 
                                       steer=0.0,
                                       brake=self.action_state)
        self.ego_vehicle.apply_control(control)
        
        # retrieve data from sensors 
        if not self.disable_rendering:
            snapshot, image = self.tick(timeout=2.0)
        else:
            snapshot = self.tick(timeout=2.0)[0]

        if not self.collision_queue.empty():
            collision = self.collision_queue.get().normal_impulse
            is_collision = True
        else:
            collision = None
            is_collision = False
        
        distance = self._compute_distance()
        velocity = self._compute_velocity()

        if self.image_observation:
            self.image = self._get_image_raw_data(image)
            #image.save_to_disk("{}.png".format(str(self.step_num).zfill(3)))
            self.step_num += 1 
            obs = {'velocity': velocity, 'distance': distance}
            obs['image'] = self.image
        else:
            obs = np.array([distance, velocity], dtype=np.float32)

        is_stop = velocity <= 0.0
        done = is_collision or is_stop

        # compute reward
        if done:
            info, reward = self.compute_reward(distance, collision)
        else:
            reward = 0.0
            info = {'is_collision': False, 'is_stop': False}
        
        # penalize the agent for making instant brake
        #if action_diff > 0.2:
        #    reward -= 5.0
        
        return obs, reward, done, info

    def _get_image_raw_data(self, image):
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        array = array[:, :, :3][:, :, ::-1]
        return array

    def _compute_distance(self):
        distance = math.hypot(self.ego_vehicle.get_location().x-self.obstacle_vehicle.get_location().x,
                      self.ego_vehicle.get_location().y-self.obstacle_vehicle.get_location().y) \
                      - self.extending_offset
                      #- self.ego_vehicle.bounding_box.extent.x - self.leading_vehicle.bounding_box.extent.x
        #distance = self.obstacle_vehicle.get_location().y - self.ego_vehicle.get_location().y \
        #    - self.extending_offset
        #    #- self.ego_vehicle.bounding_box.extent.x - self.obstacle_vehicle.bounding_box.extent.x
        return distance
    
    def _compute_velocity(self):
        velocity = math.hypot(self.ego_vehicle.get_velocity().x, self.ego_vehicle.get_velocity().y)
        return velocity

    def reset(self):
        # Clean all vehicles before reset the environment
        for i, _ in enumerate(self.actors):
            if self.actors[i] is not None:
                self.actors[i].destroy()
                self.actors[i] = None
        self.actors = []
        self.step_num = 0


        init_distance_bound = [45.0, 60.0]
        init_velocity_bound = [10.0, 25.0]
        
        while True:
            distance = np.array([np.random.uniform(*init_distance_bound)])
            velocity = np.array([np.random.uniform(*init_velocity_bound)])

            ego_pos, obstacle_pos = self.generate_vehicles_position(distance)

            self.spawn_obstacle_vehicle(obstacle_pos)
            self.spawn_ego_vehicle(ego_pos)

            if self.ego_vehicle is not None:
                break

        self.setup_sensors()
        for i in range(10):
            if not self.disable_rendering:
                snapshot, image = self.tick(timeout=2.0)
            else:
                snapshot = self.tick(timeout=2.0)[0]
        if not self.disable_rendering:
            #image.save_to_disk("{}.png".format(str(self.step_num).zfill(3)))
            self.step_num += 1 
            self.image = self._get_image_raw_data(image)

        self.set_ego_vehicle_velocity(velocity)

        #if not self.disable_rendering:
        #    snapshot, image = self.tick(timeout=2.0)
        #    self.image = self._get_image_raw_data(image)
        #else:
        #    snapshot = self.tick(timeout=2.0)[0]

        if not self.collision_queue.empty():
            collision = self.collision_queue.get().normal_impulse
            is_collision = True
            raise Exception("Collision happened at the beginning of the episode")
        else:
            is_collision = False

        if self.image_observation:
            obs = {'velocity': velocity.item(), 'distance': distance.item()}
            obs['image'] = self.image
        else:
            obs = np.array([distance.item(), velocity.item()], dtype=np.float32)
        self.action_state = 0.0
        return obs  # reward, done, info can't be included

    def render(self, mode="human"):
        if self.disable_rendering:
            raise Exception("Rendering is disabled, \
                            please set disable_rendering to False")
        
        try:
            import pygame
        except ImportError:
            raise DependencyNotInstalled(
                "pygame is not installed, please install it with `pip install pygame`."
                )
        
        if self.screen is None:
            pygame.init()
            if mode == "human":
                pygame.init()
                self.screen = pygame.display.set_mode(
                    (self.screen_width, self.screen_height)
                )
            else:
                self.screen = pygame.Surface((self.screen_width, self.screen_height))
        
        if self.clock is None:
            self.clock = pygame.time.Clock()
        
        self.surf = pygame.surfarray.make_surface(self.image.swapaxes(0, 1))            
        self.screen.blit(self.surf, (0, 0))
        
        if mode == "human":
            pygame.event.pump()
            self.clock.tick(self.metadata["render_fps"])
            pygame.display.flip()
        
        elif mode == "rgb_array":
            return np.transpose(
                np.array(pygame.surfarray.array3d(self.screen)), (1, 0, 2)
            )
        

    def close(self):
        for i, _ in enumerate(self.actors):
            if self.actors[i] is not None:
                self.actors[i].destroy()
        self.carla_server.stop()
        if self.screen is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
