import os
import glob
import cv2
from tqdm import tqdm
import numpy as np
import sys

sys.path.insert(0, '/cis/home/knaraya4/alignmnet_code/retinaface/')
from retinaface.retinaface_detection import RetinaFaceDetection
from align_faces import warp_and_crop_face, get_reference_facial_points

if len(sys.argv) < 2:
    print("Usage: python script_name.py <folder_name>")
    sys.exit(1)

folder_name = sys.argv[1]  # Get the folder name from the command line argument

# Assuming the base directory for images is structured similarly to the videos
image_fold = f'/cis/home/knaraya4/data/tinyface/{folder_name}/*.jpg'  # Adjusted to use specific folder

# Define the destination directory for aligned faces
dest_dir = '/cis/home/knaraya4/data/tinyface_aligned_112/'

# Parameters for face alignment
default_square = True
inner_padding_factor = 0.01
outer_padding = (0, 0)
reference_5pts = get_reference_facial_points((112, 112), inner_padding_factor, outer_padding, default_square)

# Initialize the face detector
facedetector = RetinaFaceDetection(base_dir='/mnt/store/knaraya4/alignmnet_code')

img_dirs = glob.glob(image_fold)
for img_path in tqdm(img_dirs):
    list_img_path = img_path.split('/')
    img_name = list_img_path[-1]
    id_name = folder_name  # The folder name is directly taken from the command line

    write_name = os.path.join(dest_dir, id_name)
    if not os.path.exists(write_name):
        os.makedirs(write_name)
    
    frame_img = cv2.imread(img_path)
    facebs, landms = facedetector.detect(frame_img)
    
    if len(facebs) > 0:
        faceb, facial5points = facebs[0], landms[0]
        facial5points = np.reshape(facial5points, (2, 5))
        frame_img, _ = warp_and_crop_face(frame_img, facial5points, reference_pts=reference_5pts, crop_size=(180, 180))
        
        img_name = os.path.join(dest_dir, id_name, img_name)
        name = os.path.join(write_name, img_name)
        cv2.imwrite(name, frame_img)