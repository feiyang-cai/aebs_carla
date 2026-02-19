distance = -63.287637234733886
""" Scenario Description
Please describe the senario...
"""

## SET MAP AND MODEL (i.e. definitions of all referenceable vehicle types, road library, etc)
townID = 1
param map = localPath('/home/feiyang/Documents/scenic_generation/Scenic/tests/formats/opendrive/maps/CARLA/Town0{}.xodr'.format(townID))  # or other CARLA map that definitely works
param carla_map = 'Town0{}'.format(townID)

model scenic.simulators.carla.model

## CONSTANTS
EGO_MODEL = "vehicle.tesla.cybertruck"
LEADING_MODEL = "vehicle.audi.a2"

## DEFINING SPATIAL RELATIONS
# Please refer to scenic/domains/driving/roads.py how to access detailed road infrastructure
# 'network' is the 'class Network' object in roads.py

# make sure to put '*' to uniformly randomly select from all elements of the list, 'lanes'
lane = Uniform(*network.lanes)

leadCarPosition = OrientedPoint on lane.centerline #Car on lane.centerline
egoCarPosition = OrientedPoint following roadDirection from leadCarPosition by distance

leadCar = Car at leadCarPosition,
        with name "lead",
        with blueprint LEADING_MODEL

ego = Car at egoCarPosition,
        with name "ego",
        with blueprint EGO_MODEL

require (distance to intersection) > 10
require (leadCarPosition.heading == egoCarPosition.heading)