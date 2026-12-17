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
POSITION_TOLERANCE_M = 0.015

def load_gripper_chain():
	path = Path(__file__).with_name("so101_rrz.urdf")
	# path = Path(__file__).with_name("so101_new_calib.urdf")
	# return ikpy.chain.Chain.from_urdf_file(str(path), tip="gripper_link")
	return ikpy.chain.Chain.from_urdf_file(str(path), tip="gripper_frame_joint")



def set_motion_limits(robot, velocity, acceleration):
	for joint in JOINT_NAMES:
		robot.bus.write("Goal_Velocity", joint, velocity)
		robot.bus.write("Acceleration", joint, acceleration)


def send_joint_positions(robot, joint_positions):
	action = {f"{joint}.pos": float(np.rad2deg(angle))
			  for joint, angle in joint_positions.items()}
	return robot.send_action(action)


def read_joint_angles(robot, chain):
	observation = robot.get_observation()
	return np.array([np.deg2rad(observation[f"{link.name}.pos"])
					 if link.joint_type == "revolute" else 0.0
					 for link in chain.links])


def wait_for_target(robot, chain, target, tolerance=POSITION_TOLERANCE_M):
	while True:
		angles = read_joint_angles(robot, chain)
		position = chain.forward_kinematics(angles)[:3, 3]
		e = np.linalg.norm(position - target)
		# print(f'{e=}')
		if e <= tolerance:
			return
		time.sleep(0.05)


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

	height = 0.05

	points = np.array([
		[0.05,-0.05,height],
		[0.1,-0.05,height],
		[0.15,-0.05,height],
		[0.05,0,height],
		[0.1,0,height],
		[0.15,0,height],
		[0.05,0.05,height],
		[0.1,0.05,height],
		[0.15,0.05,height],
	])

	ik = np.zeros(7)
	DOWN = np.array([0.0, 0.0, -1.0])


	while True:
		for pt in points:
			print(pt)

			# ik = my_chain.inverse_kinematics(pt)
			ik = my_chain.inverse_kinematics(pt, optimizer='scalar')
			# ik = my_chain.inverse_kinematics(pt, optimizer='least_squares')
			# ik = my_chain.inverse_kinematics(pt, initial_position=[False, *ik[1:]], optimizer='least_squares')
			# ik = my_chain.inverse_kinematics(pt)
			# ik = my_chain.inverse_kinematics(pt, optimizer='least_squares')


			# ik = my_chain.inverse_kinematics(pt, optimizer='scalar',target_orientation=DOWN, orientation_mode="Z")


			# angles = chain.inverse_kinematics(
		    #     target,
		    #     target_orientation=DOWN,
		    #     orientation_mode="Z",
		    #     initial_position=[angle if active else False
		    #                       for angle, active in zip(seed, chain.active_links_mask)],
		    #     optimizer="least_squares",
		    # )

			# angles = chain.inverse_kinematics(
            #     target, initial_position=[False, *angles[1:]], optimizer="scalar"
            # )

			send_joint_positions(robot, dict(zip(JOINT_NAMES, ik[1:])))
			wait_for_target(robot, my_chain, pt)
			time.sleep(0.5)
			# input()

if __name__=='__main__':
	main()
