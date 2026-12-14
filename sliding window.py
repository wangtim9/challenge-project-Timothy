import os

import cv2

from PIL import Image

import numpy as np

from utils import get_limits

from window import sliding_window

#desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")

cap = cv2.VideoCapture(r"D:\wangtim27\Documents\gnwb vid.mp4")

maroon, burp = [50,62,126], [90,81,140]#Bowser
cyan = [129,133,80]#G&W
black = [3,3,0]
#pink = [116,162,189]

lowerLimit1, upperLimit1 = get_limits(color=black)
lowerLimit_m, upperLimit_m = get_limits(color=maroon)
#lowerLimit_p, upperLimit_p = get_limits(color=pink)
lowerLimit_b, upperLimit_b = get_limits(color=burp)

def countingblack(mask, step):
       
    small_mask = mask[::step, ::step] > 0#taking every stepth pixel

    non_black = np.count_nonzero(small_mask)
    total = small_mask.size

    return (1.0 - (non_black / total)) < 0.7

while True:
    x_list = []
    y_list = []

    ret, frame = cap.read()

    hsvImage = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    grayImage = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    thresh = 20
    im_bw = cv2.threshold(grayImage, thresh, 255, cv2.THRESH_BINARY)[1]

    #hsvImage[917:1131, 1180:1555] = 0#removing character icon

    #hsvImage[912:1126, 400:780] = 0#removing character icon

    #hsvImage[0:65, 204:1700] = 0#removing overlay

    im_bw[0:1700, 10:225] = 255

    edge = cv2.Canny(im_bw, 100, 200)

    mask = cv2.inRange(frame, lowerLimit1, upperLimit1)

    #if mask is not None:
   
    kernel = np.ones((10,12),np.uint8)

    opening = cv2.morphologyEx(im_bw, cv2.MORPH_OPEN, kernel)#eroding things smaller than this kernel

    contours, hierarchy = cv2.findContours(opening, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    cv2.drawContours(frame, contours, -1, (0,255,0), 3)
        
    """mask_ = Image.fromarray(opening)#new mask made with the things above removed

        bbox = mask_.getbbox()
       
        if bbox is not None:
            x1, y1, x2, y2 = bbox

            if (x2-x1)*(y2-y1) < 80000:

                frame = cv2.rectangle(frame, (x1-20, y1-20), (x2+20, y2+20), (0,255,0), 2)

                cv2.putText(frame, 'G&W', (x1-20, y1-20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)"""
    
    """mask_m = cv2.inRange(hsvImage, lowerLimit_m, upperLimit_m)
    #mask_p = cv2.inRange(hsvImage, lowerLimit_p, upperLimit_p)
    mask_b = cv2.inRange(hsvImage, lowerLimit_b, upperLimit_b)
    mask_combined = cv2.bitwise_or(mask_m, mask_b)

    blur = cv2.GaussianBlur(mask_combined, (81, 81), 0)

    edge = cv2.Laplacian(blur, cv2.CV_64F, 1)
   
    for (x, y, window) in sliding_window(edge, stepSize=40, windowSize=(150, 150)):
        # if the window does not meet desired window size, ignore it
        if window.shape[0] != 150 or window.shape[1] != 150:
            continue
       
        if countingblack(mask = window, step = 8) == True:
            x_list.append(x)
            y_list.append(y)

    if len(x_list) > 0:
        frame = cv2.rectangle(frame, (min(x_list), min(y_list)), (max(x_list)+150, max(y_list)+150), (0,255,0), 2)
    #print(x_list)"""
    cv2.imshow('frame', edge)
       
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break      
