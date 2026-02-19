from gym import ObservationWrapper
from gym.spaces import Box
import numpy as np
from PIL import Image

class ResizeObservation(ObservationWrapper):

    def __init__(self, env, shape):
        super(ResizeObservation, self).__init__(env)
        if isinstance(shape, int):
            shape = (shape, shape)
        assert all(x > 0 for x in shape), shape

        self.shape = tuple(shape)

        obs_shape = self.shape + self.observation_space['image'].shape[2:]

        self.observation_space['image'] = Box(low=0, high=255, shape=obs_shape, dtype=np.uint8)
        self.observation_space['velocity'] = Box(low=0, high=1.0, shape=(1,), dtype=np.float32)

    def observation(self, observation):
        #import cv2

        img = Image.fromarray(observation['image'])
        img = img.crop((250, 250, 550, 550))
        img = img.resize(self.shape[::-1])
        #observation['image'] = cv2.resize(
        #    observation['image'], self.shape[::-1], interpolation=cv2.INTER_LINEAR
        #)
        observation['image'] = np.array(img)
        observation['velocity'] = np.array([observation['velocity'] / 30.0])
        return observation

class NormalizeObservation(ObservationWrapper):

    def __init__(self, env):
        super(NormalizeObservation, self).__init__(env)
        self.observation_space = Box(low = np.array([0.0, 0.0], dtype=np.float32),
                                     high=np.array([1.0, 1.0], dtype=np.float32), dtype=np.float32)

    def observation(self, observation):
        assert observation.shape == (2,)
        observation = np.array([observation[0]/60.0, observation[1]/30.0])

        return observation