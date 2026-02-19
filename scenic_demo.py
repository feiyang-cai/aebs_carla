import scenic
import time
import scenic.simulators.carla.utils.utils as utils

line = 'distance_threshold = -50'
file_path = 'scenarios.scenic'
with open(file_path, 'r') as f:
    lines = f.readlines()
with open(file_path, 'w') as f:
    lines[0] = line + '\n'
    f.writelines(lines)
    

scenario = scenic.scenarioFromFile('scenarios.scenic')
scene, _ = scenario.generate()
ego_object = scene.objects[0]
lead_object = scene.objects[1]
print(ego_object.position)
print(lead_object.position)

#loc = utils.scenicToCarlaLocation(ego_object.position, world=self.world, blueprint=obj.blueprint)
#rot = utils.scenicToCarlaRotation(ego_object.heading)
#print(loc, rot)
#loc = utils.scenicToCarlaLocation(lead_object.position, world=self.world, blueprint=obj.blueprint)
#rot = utils.scenicToCarlaRotation(lead_object.heading)
#print(loc, rot)

