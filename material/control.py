import warnings

import math, time
import numpy as np
import argparse
from pathlib import Path

import ikpy.chain
from ikpy.inverse_kinematics import inverse_kinematic_optimization
from ikpy.utils import geometry

import numpy as np

from utils.arms import Arm

from utils.utils import *

JOINT_NAMES = [
	'shoulder_pan',
	'shoulder_lift',
	'elbow_flex',
	'wrist_flex',
	'wrist_roll',
	'gripper',
]

def load_gripper_chain():
	path = Path(__file__).with_name("so101_rrz.urdf")
	return ikpy.chain.Chain.from_urdf_file(str(path), tip="gripper_link")


def set_motion_limits(robot, velocity, acceleration):
	for joint in JOINT_NAMES:
		robot.bus.write("Goal_Velocity", joint, velocity)
		robot.bus.write("Acceleration", joint, acceleration)


def send_joint_positions(robot, joint_positions):
	action = {f"{joint}.pos": float(np.rad2deg(angle))
			  for joint, angle in joint_positions.items()}
	return robot.send_action(action)


def main():
	warnings.filterwarnings("ignore")
	np.set_printoptions(precision=2)

	my_chain = load_gripper_chain()
	my_chain.active_links_mask[0]=False

	parser = argparse.ArgumentParser()
	parser.add_argument("--port")
	args = parser.parse_args()

	robot = Arm.pick(args.port).follower()
	robot.connect()
	robot.bus.disable_torque()
	# print(f'{connect=}')

	# IMPORTANT for setting maximum velocity and acceleration
	# v = 500
	# a = 10
	v = 1000
	a = 20
	set_motion_limits(robot, v, a)

	target_offset = [ 0.25, 0, 0.2]

	# points on a vertical line
	# points = []
	# length = 0.1
	# N = 30
	# ls = np.linspace(-length, length, N)
	# ls = np.hstack((ls,ls[::-1]))

	# for x in ls:
	# 	pt = np.array([0,0, x])+target_offset
	# 	points.append(pt)

	# points on a circle
	points = []
	radius = 0.1
	N = 60
	ls = np.linspace(0, 2*np.pi, N)
	for x in ls:
		pt = np.array([radius*np.sin(x), radius*np.cos(x), 0])+target_offset

		points.append(pt)
	points = np.array(points)

	print(points)

	# plt.clf()
	# ax = plt.axes(projection='3d')
	# plt.plot(points[:,0],points[:,1],points[:,2], 'r.')
	# plt.show()
	# return

	ik = np.zeros(7)

	while True:
		for pt in points:
			# print(pt)

			ik = my_chain.inverse_kinematics(pt, initial_position=[False, *ik[1:]], optimizer='scalar')
			# ik = my_chain.inverse_kinematics(pt, initial_position=[False, *ik[1:]], optimizer='least_squares')
			# ik = my_chain.inverse_kinematics(pt)
			# ik = my_chain.inverse_kinematics(pt, optimizer='least_squares')

			

			# angles = chain.inverse_kinematics(
            #     target, initial_position=[False, *angles[1:]], optimizer="scalar"
            # )

			send_joint_positions(robot, dict(zip(JOINT_NAMES, ik[1:])))
			time.sleep(0.1)
			# time.sleep(0.2)
			# time.sleep(0.5)

if __name__=='__main__':
	main()
