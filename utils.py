import os

import cv2

import numpy as np

def get_limits(color):

    c = np.uint8([[color]])
    hsvC = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)

    lowerLimit = max(0, int(hsvC[0][0][0]) - 8), 60, 80
    upperLimit = min(179, int(hsvC[0][0][0]) + 1), 200, 200

    lowerLimit = np.array(lowerLimit, dtype = np.uint8)
    upperLimit = np.array(upperLimit, dtype = np.uint8)


    return lowerLimit, upperLimit
