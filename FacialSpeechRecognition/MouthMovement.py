import cv2
import mediapipe as mp  
import numpy as np


# A fuller set of lip contour points than FacialMesh.py's REGIONS["mouth"]
# (which only has 6 points, enough for a rough displacement estimate but
# not enough to capture actual mouth shape for phoneme classification).
# Order is fixed — must stay consistent across every frame/sample you record.
MOUTH_LANDMARK_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,   # outer lip contour
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,    # inner lip contour
]


# Reference points used for scale normalization (outer eye corners).
# Interocular distance stays roughly constant regardless of expression,
# so it's a stable yardstick for "pixels per real-world unit" at whatever
# distance you are from the camera.
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263 


def ExtractMouthMovement(allMeshPoints):  
    return allMeshPoints[MOUTH_LANDMARK_INDICES]  



def NormalizeMouthMovements(all_points): 
    """
    Accounts for  
        - Different Facial Structures
        - Distance from Camera  
        - Position in Camera Frame
    """  
    mouth_points = ExtractMouthMovement(all_points) 
    eye_dist = np.linalg.norm(all_points[LEFT_EYE_OUTER] - all_points[RIGHT_EYE_OUTER])
    if eye_dist == 0:
        eye_dist = 1.0  # avoid divide-by-zero on a bad/failed detection frame
 
    centroid = mouth_points.mean(axis=0)
    normalized = (mouth_points - centroid) / eye_dist
 
    return normalized


