# ==========================================
# RICE HEALTH APP - TEXTURE ANALYSIS MODULE
# ==========================================
# This file looks for patterns, spots, and edge densities in the image.

import cv2 # Computer Vision library | CHANGE: Update if using a different image processing library
import numpy as np # Numerical math library | CHANGE: Standard dependency

def analyze_texture(img, sensitivity=1.0, return_metrics=False, leaf_mask=None): # Texture analysis function | CHANGE: Add 'min_edge_threshold'
    """
    Analyze texture patterns in rice to detect potential diseases.
    If leaf_mask is provided, calculations are restricted strictly to the rice leaf tissue,
    preventing brown tables, dark soil, or black backgrounds from falsely triggering disease rules.
    """
    # --- 1. PREPARE THE IMAGE ---
    # Convert to grayscale to focus on shapes/lines rather than color
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # Convert BGR image to grayscale
    
    # Blur to remove noise (low-pass filter)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0) # Apply Gaussian blur to smooth the image | CHANGE: (3,3) for sharper detail, (7,7) for smoother
    
    # --- 2. FIND EDGES (TEXTURE) ---
    # Canny Edge Detection identifies boundaries of spots and lesions.
    edges = cv2.Canny(blurred, 50, 150) # Use Canny algorithm to find edges in the blurred image | CHANGE: (30, 100) for more sensitive detection
    
    # --- 3. COLOR PATTERN RECOGNITION ---
    # While color_analysis.py looks at health, we look for specific symptom colors.
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) # Convert original BGR image to HSV color space
    
    # Straw/Tan range (Bacterial Panicle Blight & Bacterial Leaf Blight lesions)
    # Warm desaturated dried leaf tissue: Hue 12-26, low/medium Saturation 18-95, Value >= 130
    lower_straw = np.array([12, 18, 130]) # Lower bound for straw/tan dried tissue
    upper_straw = np.array([26, 95, 255]) # Upper bound (saturation capped at 95 to prevent capturing vibrant yellow/green leaves)
    straw_mask = cv2.inRange(hsv, lower_straw, upper_straw) # Create mask for straw-colored pixels
    
    # White/Pale range (Hispa, White Tip, Advanced Blight Bleached Center)
    lower_white = np.array([0, 0, 150]) # Lower bound for white/scraped symptoms
    upper_white = np.array([180, 50, 255]) # Upper bound for white symptoms (saturation <= 50)
    white_mask = cv2.inRange(hsv, lower_white, upper_white) # Create mask for white/bleached pixels

    # Brown/rust range (Blast, Brown Spot)
    # Strictly genuine necrotic tissue: dark or medium-toned (Val <= 185)
    # Never includes bright cream, straw, or bleached paper tissue (Val > 185)
    lower_brown = np.array([4, 40, 35]) # Lower bound for brown necrotic tissue
    upper_brown = np.array([22, 255, 185]) # Upper bound for brown necrotic tissue
    brown_mask = cv2.inRange(hsv, lower_brown, upper_brown) # Create mask for brown-colored pixels
    # Disambiguate: remove bleached straw/white tissue from brown mask
    bleached_or_straw = cv2.bitwise_or(straw_mask, white_mask)
    brown_mask = cv2.bitwise_and(brown_mask, cv2.bitwise_not(bleached_or_straw))
    
    # Black/Dark range (Black Kernel)
    lower_black = np.array([0, 0, 0]) # Define lower bound for black spots (pure black)
    upper_black = np.array([180, 255, 40]) # Define upper bound for black spots (dark gray)
    black_mask = cv2.inRange(hsv, lower_black, upper_black) # Create a mask for black/dark pixels

    # Yellow range (False Smut, Tungro)
    lower_yellow = np.array([25, 100, 100]) # Define lower bound for disease-related yellowing | CHANGE: [20, 80, 80]
    upper_yellow = np.array([35, 255, 255]) # Define upper bound for disease-related yellowing | CHANGE: [40, 255, 255]
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow) # Create a mask for yellow pixels
    
    # Orange range (Leaf Scald)
    lower_orange = np.array([5, 80, 80]) # Define lower bound for orange/reddish symptoms
    upper_orange = np.array([20, 255, 255]) # Define upper bound for orange/reddish symptoms
    orange_mask = cv2.inRange(hsv, lower_orange, upper_orange) # Create a mask for orange pixels
    
    # Gray range (Stackburn)
    lower_gray = np.array([0, 0, 100]) # Define lower bound for gray lesions (mid-gray)
    upper_gray = np.array([180, 30, 180]) # Define upper bound for gray lesions (darker gray) | CHANGE: [180, 50, 200]
    gray_mask = cv2.inRange(hsv, lower_gray, upper_gray) # Create a mask for gray pixels
    
    # --- 4. CALCULATE RATIOS (CONSTRAINED TO LEAF IF AVAILABLE) ---
    if leaf_mask is not None and cv2.countNonZero(leaf_mask) > 100:
        norm_pixels = cv2.countNonZero(leaf_mask)
        raw_brown  = float(cv2.countNonZero(cv2.bitwise_and(brown_mask, leaf_mask))) / norm_pixels
        raw_straw  = float(cv2.countNonZero(cv2.bitwise_and(straw_mask, leaf_mask))) / norm_pixels
        raw_black  = float(cv2.countNonZero(cv2.bitwise_and(black_mask, leaf_mask))) / norm_pixels
        raw_white  = float(cv2.countNonZero(cv2.bitwise_and(white_mask, leaf_mask))) / norm_pixels
        raw_yellow = float(cv2.countNonZero(cv2.bitwise_and(yellow_mask, leaf_mask))) / norm_pixels
        raw_orange = float(cv2.countNonZero(cv2.bitwise_and(orange_mask, leaf_mask))) / norm_pixels
        raw_gray   = float(cv2.countNonZero(cv2.bitwise_and(gray_mask, leaf_mask))) / norm_pixels

        edges_in_leaf = cv2.bitwise_and(edges, leaf_mask)
        edge_density = float(np.sum(edges_in_leaf > 0)) / norm_pixels
    else:
        total_pixels = img.shape[0] * img.shape[1] # Calculate the total number of pixels in the image
        raw_brown  = float(cv2.countNonZero(brown_mask)) / total_pixels if total_pixels > 0 else 0
        raw_straw  = float(cv2.countNonZero(straw_mask)) / total_pixels if total_pixels > 0 else 0
        raw_black  = float(cv2.countNonZero(black_mask)) / total_pixels if total_pixels > 0 else 0
        raw_white  = float(cv2.countNonZero(white_mask)) / total_pixels if total_pixels > 0 else 0
        raw_yellow = float(cv2.countNonZero(yellow_mask)) / total_pixels if total_pixels > 0 else 0
        raw_orange = float(cv2.countNonZero(orange_mask)) / total_pixels if total_pixels > 0 else 0
        raw_gray   = float(cv2.countNonZero(gray_mask)) / total_pixels if total_pixels > 0 else 0

        hist = cv2.calcHist([edges], [0], None, [256], [0, 256]) # Generate a histogram of edge pixel intensities
        edge_density = np.sum(hist[50:]) / total_pixels if total_pixels > 0 else 0

    brown_ratio = raw_brown * sensitivity
    straw_ratio = raw_straw * sensitivity
    black_ratio = raw_black * sensitivity
    white_ratio = raw_white * sensitivity
    yellow_ratio = raw_yellow * sensitivity
    orange_ratio = raw_orange * sensitivity
    gray_ratio = raw_gray * sensitivity
    
    # Debug report
    print(f"Texture Analysis - Edge density: {edge_density}, Brown ratio: {brown_ratio}, " +
          f"Straw ratio: {straw_ratio}, Black ratio: {black_ratio}, White ratio: {white_ratio}, " +
          f"Yellow ratio: {yellow_ratio}, Orange ratio: {orange_ratio}, Gray ratio: {gray_ratio}")
    
    # --- 6. DISEASE LOGIC RULES ---
    possible_diseases = []
    
    # RULE: Brown Spot (Brown presence, low gray center)
    if brown_ratio > 0.03:
        possible_diseases.append("Brown Spot")
        
    # RULE: Leaf Streak (Thin linear streaks)
    if brown_ratio > 0.05 and edge_density > 0.10:
        possible_diseases.append("Leaf Streak")

    # RULE: Blight (Streaks - white/straw bleached necrosis along leaf blade)
    if (straw_ratio > 0.04 or white_ratio > 0.03 or (straw_ratio + white_ratio > 0.055)) and edge_density > 0.035:
        possible_diseases.append("Blight")
    elif edge_density > 0.10 and (straw_ratio > 0.05 or white_ratio > 0.05):
        possible_diseases.append("Blight")
    
    # RULE: Blast (Brown borders with gray, pale, or whitish centers)
    if brown_ratio > 0.015 and (gray_ratio > 0.005 or white_ratio > 0.005 or straw_ratio > 0.008): 
        possible_diseases.append("Blast")
        
    # --- 7. CLEAN UP RESULTS ---
    possible_diseases = list(set(possible_diseases))

    if return_metrics:
        return possible_diseases, {
            'edge_density': float(edge_density),
            'brown_ratio': float(raw_brown),
            'straw_ratio': float(raw_straw),
            'black_ratio': float(raw_black),
            'white_ratio': float(raw_white),
            'yellow_ratio': float(raw_yellow),
            'orange_ratio': float(raw_orange),
            'gray_ratio': float(raw_gray)
        }
    return possible_diseases
