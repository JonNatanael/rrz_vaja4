import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from numpy.linalg import inv
import matplotlib.patheffects as path_effects

from workspace_utils import *

def get_tags():
	calib_fn = 'calibration.yaml'
	M, D = load_calibration(calib_fn)

	fn = 'images/capture1.png'
	im = cv2.imread(fn)

	# im = cv2.undistort(im, M, D)
	im = cv2.rotate(im, cv2.ROTATE_180)

	aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
	arucoParams = cv2.aruco.DetectorParameters()

	(corners, ids, rejected) = cv2.aruco.detectMarkers(im, aruco_dict, parameters=arucoParams)
	cv2.aruco.drawDetectedMarkers(im, corners, ids)

	tag_size = 0.04

	for i in range(len(corners)):
		rvec, tvec, markerPoints = cv2.aruco.estimatePoseSingleMarkers([corners[i]], tag_size, M, D)
					
		cv2.drawFrameAxes(im, M, D, rvec, tvec, tag_size)

	im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


	plt.clf()
	# plt.subplot(1,2,1)
	plt.imshow(im)
	plt.show()

def draw_workspace():

	# mapping = {0: (-14, 24), 1: (9,24), 2: (32,24), 3: (32,29), 4: (9,29), 5: (-14, -29)}
	mapping = np.array([
		[-14, 29],
		[9,29],
		[37,29],
		[37,-29],
		[9,-29],
		[-14, -29]
	])
	# mapping = np.hstack((mapping[:,1],mapping[:,0]))

	mapping[:, [0, 1]] = mapping[:, [1, 0]]
	mapping[:,0]*=-1
	# mapping[:,1]*=-1
	mapping[:,0]+=np.abs(np.min(mapping[:,0]))
	mapping[:,1]+=np.abs(np.min(mapping[:,1]))
	mapping*=10
	print(f'{mapping=}')

	calib_fn = 'calibration.yaml'
	M, D = load_calibration(calib_fn)

	fn = 'images/capture1.png'
	im = cv2.imread(fn)

	# im = cv2.undistort(im, M, D)
	im = cv2.rotate(im, cv2.ROTATE_180)

	aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
	arucoParams = cv2.aruco.DetectorParameters()

	(corners, ids, rejected) = cv2.aruco.detectMarkers(im, aruco_dict, parameters=arucoParams)

	# print(corners)

	pixel_corners = np.zeros((6,2))

	for c, id in zip(corners, ids):
		# c = corners[i]
		c = c[0]
		# print(c)
		plt.plot(c[0,0], c[0,1], 'r*')
		if id==0 or id==1:
			pixel_corners[id,:]=c[1,:]
		elif id==2:
			pixel_corners[id,:]=c[2,:]
		elif id==3:
			pixel_corners[id,:]=c[3,:]
		else:
			pixel_corners[id,:]=c[0,:]

	print(f'{pixel_corners=}')


	H1, _ = cv2.findHomography(pixel_corners.astype(np.float32), mapping.astype(np.float32))
	print(f'{H1=}')


	im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

	width = height = 1000
	height_margin = 0
	width = np.max(mapping[:,0])
	height = np.max(mapping[:,1])+height_margin

	im_dst = cv2.warpPerspective(im, H1, (width,height))
	# im_dst = cv2.rotate(im_dst, cv2.ROTATE_180)


	plt.clf()
	plt.subplot(2,2,1)
	plt.imshow(im)
	for i, c in enumerate(pixel_corners):
		plt.plot(c[0], c[1], 'r*')
		plt.text(c[0]+5, c[1]+5, str(i))

	H_inv = np.linalg.inv(H1)
	for i, p in enumerate(mapping):
		print(f'{p=}')
		p = np.array([p[0], p[1], 1]).T
		p_ = H_inv@p
		p_ /= p_[-1]
		print(f'{p_=}')
		plt.plot(p_[0], p_[1], 'b.')
		plt.text(p_[0]+5, p_[1]+5, str(i))

	plt.subplot(2,2,2)
	# plt.plot(mapping[:,0], mapping[:,1], 'r*')
	for i, m in enumerate(mapping):
		plt.plot(m[0], m[1], 'r*')
		plt.text(m[0]+5, m[1]+5, str(i))
	# plt.gca().invert_xaxis()
	# plt.gca().invert_yaxis()

	plt.subplot(2,2,3)
	plt.imshow(im_dst)
	# plt.gca().invert_xaxis()
	plt.gca().invert_yaxis()



	plt.show()

# H1=np.array([[ 3.31068650e-01, -1.33827627e-01, -2.07192746e+01],
# 	[ 6.13960812e-03, -5.26319479e-01,  5.25144595e+02],
# 	[ 6.82183196e-06, -4.79732391e-04,  1.00000000e+00]])

H1=np.array([[ 3.33920295e-01, -1.27954330e-01, -2.70922119e+01],
       [-1.25518065e-02, -5.19240483e-01,  5.50939961e+02],
       [-2.03983484e-05, -4.28122833e-04,  1.00000000e+00]])
	
def remap_grid():

	

	mapping=np.array([[  0,   0],
		[  0, 230],
		[  0, 510],
		[580, 510],
		[580, 230],
		[580,   0]])

	width = np.max(mapping[:,0])
	height = np.max(mapping[:,1])
	print(f'{width=} {height=}')

	fn = 'images/capture1.png'
	im = cv2.imread(fn)

	im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


	# im = cv2.undistort(im, M, D)
	im = cv2.rotate(im, cv2.ROTATE_180)

	im_dst = cv2.warpPerspective(im, H1, (width,height))

	# get grid points

	grid_pts = []
	step = 50
	start = 40
	for x in range(start, width, step):
		for y in range(start, height, step):
			grid_pts.append([x,y])

	grid_pts = np.array(grid_pts)
	ms = 3

	plt.clf()
	plt.subplot(2,2,1)
	plt.imshow(im)

	H_inv = np.linalg.inv(H1)

	for x,y in grid_pts:
		p = np.array([x, y, 1]).T
		p_ = H_inv@p
		p_ /= p_[-1]
		# print(f'{p_=}')
		plt.plot(p_[0], p_[1], 'b.', markersize=ms)

	plt.subplot(2,2,2)
	plt.imshow(im_dst)
	plt.scatter(grid_pts[:,0], grid_pts[:,1], s=ms, c='b')
	plt.gca().invert_yaxis()


	plt.show()

def real_units():

	# map H1 to robot CS

	mapping=np.array([[  0,   0],
		[  0, 230],
		[  0, 510],
		[580, 510],
		[580, 230],
		[580,   0]])
	width = np.max(mapping[:,0])
	height = np.max(mapping[:,1])

	ws = np.array([
		[-14, 29],
		[9,29],
		[37,29],
		[37,-29],
		[9,-29],
		[-14, -29]
	])

	H2, _ = cv2.findHomography(mapping.astype(np.float32), ws.astype(np.float32))
	print(f'{H2=}')

	fn = 'images/capture1.png'
	# fn = 'images/capture5.png'
	im = cv2.imread(fn)
	im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

	# im = cv2.undistort(im, M, D)
	im = cv2.rotate(im, cv2.ROTATE_180)
	im_dst = cv2.warpPerspective(im, H1, (width,height))

	origin = np.array([0,0,1]).T

	origin_dst = np.linalg.inv(H2)@origin
	origin_dst/=origin_dst[-1]

	origin_img = np.linalg.inv(H1)@np.linalg.inv(H2)@origin
	origin_img/=origin_img[-1]

	test_pt = np.array([1053, 550, 1]).T
	test_pt_dst = H1@test_pt
	test_pt_dst/=test_pt_dst[-1]

	test_pt_real = H2@H1@test_pt
	test_pt_real/=test_pt_real[-1]
	print(f'{test_pt_real=}')

	offset = 5

	plt.clf()
	plt.subplot(1,2,1)
	plt.imshow(im)
	plt.plot(origin_img[0], origin_img[1], 'r*')
	plt.plot(test_pt[0], test_pt[1], 'b.')

	plt.subplot(1,2,2)
	plt.imshow(im_dst)
	plt.plot(origin_dst[0], origin_dst[1], 'r*')
	plt.plot(test_pt_dst[0], test_pt_dst[1], 'b.')
	plt.text(test_pt_dst[0]+offset, test_pt_dst[1]+offset, f'x:{test_pt_real[0]:0.1f} y:{test_pt_real[1]:0.1f}')

	plt.gca().invert_yaxis()

	plt.show()

def full_pipeline():

	mapping = np.array([
		[-14, 29],
		[9,29],
		[37,29],
		[37,-29],
		[9,-29],
		[-14, -29]
	])
	# mapping = np.hstack((mapping[:,1],mapping[:,0]))

	mapping[:, [0, 1]] = mapping[:, [1, 0]]
	mapping[:,0]*=-1
	# mapping[:,1]*=-1
	mapping[:,0]+=np.abs(np.min(mapping[:,0]))
	mapping[:,1]+=np.abs(np.min(mapping[:,1]))
	mapping*=10
	print(f'{mapping=}')

	calib_fn = 'calibration.yaml'
	M, D = load_calibration(calib_fn)

	fn = 'images/capture1.png'
	im = cv2.imread(fn)

	# im = cv2.undistort(im, M, D)
	im = cv2.rotate(im, cv2.ROTATE_180)

	aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
	arucoParams = cv2.aruco.DetectorParameters()

	(corners, ids, rejected) = cv2.aruco.detectMarkers(im, aruco_dict, parameters=arucoParams)

	# print(corners)

	pixel_corners = np.zeros((6,2))

	for c, id in zip(corners, ids):
		# c = corners[i]
		c = c[0]
		# print(c)
		plt.plot(c[0,0], c[0,1], 'r*')
		if id==0 or id==1:
			pixel_corners[id,:]=c[1,:]
		elif id==2:
			pixel_corners[id,:]=c[2,:]
		elif id==3:
			pixel_corners[id,:]=c[3,:]
		else:
			pixel_corners[id,:]=c[0,:]

	print(f'{pixel_corners=}')


	H1, _ = cv2.findHomography(pixel_corners.astype(np.float32), mapping.astype(np.float32))
	print(f'{H1=}')


	im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

	width = height = 1000
	height_margin = 0
	width = np.max(mapping[:,0])
	height = np.max(mapping[:,1])+height_margin

	ws = np.array([
		[-14, 29],
		[9,29],
		[37,29],
		[37,-29],
		[9,-29],
		[-14, -29]
	])
	H2, _ = cv2.findHomography(mapping.astype(np.float32), ws.astype(np.float32))

	# remap points
	origin = np.array([0,0,1]).T

	origin_dst = np.linalg.inv(H2)@origin
	origin_dst/=origin_dst[-1]

	origin_img = np.linalg.inv(H1)@np.linalg.inv(H2)@origin
	origin_img/=origin_img[-1]

	test_pt = np.array([1053, 550, 1]).T
	test_pt_dst = H1@test_pt
	test_pt_dst/=test_pt_dst[-1]

	test_pt_real = H2@H1@test_pt
	test_pt_real/=test_pt_real[-1]
	print(f'{test_pt_real=}')

	im_dst = cv2.warpPerspective(im, H1, (width,height))

	# get grid points

	grid_pts = []
	step = 50
	start = 40
	for x in range(start, width, step):
		for y in range(start, height, step):
			grid_pts.append([x,y])

	grid_pts = np.array(grid_pts)
	ms = 3

	plt.clf()
	plt.subplot(2,2,1)
	plt.imshow(im)

	H_inv = np.linalg.inv(H1)

	for x,y in grid_pts:
		p = np.array([x, y, 1]).T
		p_ = H_inv@p
		p_ /= p_[-1]
		# print(f'{p_=}')
		plt.plot(p_[0], p_[1], 'b.', markersize=ms)

	plt.subplot(2,2,2)
	plt.imshow(im_dst)
	plt.scatter(grid_pts[:,0], grid_pts[:,1], s=ms, c='b')
	plt.gca().invert_yaxis()

	offset = 5

	plt.subplot(2,2,3)
	plt.imshow(im)
	plt.plot(origin_img[0], origin_img[1], 'r*')
	plt.plot(test_pt[0], test_pt[1], 'b.')

	plt.subplot(2,2,4)
	plt.imshow(im_dst)
	plt.plot(origin_dst[0], origin_dst[1], 'r*')
	plt.plot(test_pt_dst[0], test_pt_dst[1], 'b.')
	plt.text(test_pt_dst[0]+offset, test_pt_dst[1]+offset, f'x:{test_pt_real[0]:0.1f} y:{test_pt_real[1]:0.1f}')

	plt.gca().invert_yaxis()

	plt.show()


if __name__=='__main__':
	# get_tags()
	# draw_workspace()

	# remap_grid()
	# real_units()

	full_pipeline()