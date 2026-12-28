# ==========================================
# RICE HEALTH APP - COLOR ANALYSIS MODULE
# ==========================================
# This module identifies healthy vs. diseased tissue based on color ranges.
#
# BACKGROUND-SAFE DESIGN (v2):
#   Brown desks, dark soil, black cloth and cluttered backgrounds share the exact
#   same HSV colours as Brown Spot / Blast lesions, so colour alone can NEVER tell
#   them apart. This module therefore uses SPATIAL reasoning on top of colour:
#     1. Background colours are learned from the image border (k-means clustering,
#        supports multi-coloured / textured backgrounds).
#     2. Background-coloured pixels that are CONNECTED to the image border are
#        removed (a real lesion is enclosed by leaf tissue, a desk is not).
#     3. Very dark pixels (black backgrounds, deep shadows) are never lesions.
#     4. Every remaining damage blob must be surrounded by real green/yellow leaf
#        tissue, otherwise it is rejected as background clutter.

import cv2 # Computer Vision library | CHANGE: Update if using a different image processing library
import numpy as np # Numerical math library | CHANGE: Standard dependency for arrays

# Pixels darker than this HSV Value are treated as shadow / black background and are
# never counted as lesion tissue. | CHANGE: lower (e.g. 35) if very dark lesions are missed
DARK_VALUE_CUTOFF = 45

# Working resolution (longest side) for background modelling (speed on 12MP phone photos)
_BG_WORK_SIZE = 640


def _border_strip(arr, t):
    """Returns all pixels inside a frame of thickness t around the image border."""
    parts = [arr[:t], arr[-t:], arr[t:-t, :t], arr[t:-t, -t:]]
    if arr.ndim == 3:
        return np.concatenate([p.reshape(-1, arr.shape[2]) for p in parts], axis=0)
    return np.concatenate([p.reshape(-1) for p in parts], axis=0)


def _detect_background(img, healthy_colors):
    """
    Builds a mask of photo-background pixels (desk, cloth, soil, paper, black screen...).
    Plant-green pixels (including dull / shadowed green leaf tissue) are never background.
    Returns (background_mask, background_like_mask) as uint8 masks at the original resolution:
      background_mask      - confirmed background (connected to the border)
      background_like_mask - any pixel whose colour loosely matches the background colours
    """
    h, w = img.shape[:2]
    scale = min(1.0, float(_BG_WORK_SIZE) / max(h, w))
    if scale < 1.0:
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    else:
        small = img
    sh, sw = small.shape[:2]
    # Broad plant protection: vivid AND dull/dark green leaf tissue is never background
    small_hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    small_plant = cv2.bitwise_or(
        cv2.inRange(small_hsv, np.array([30, 20, 20]), np.array([95, 255, 255])),
        cv2.inRange(small_hsv, np.array([20, 60, 60]), np.array([35, 255, 255])))
    plant_bool = small_plant > 0

    # Lab with lightness down-weighted: shadows / lighting gradients mostly change L,
    # while the actual material colour (a, b chroma) stays stable.
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 0.5

    # --- A. Learn background colours from the image border ---
    t = max(2, int(round(min(sh, sw) * 0.02)))
    border_lab = _border_strip(lab, t)
    border_plant = _border_strip(small_plant, t) > 0
    candidates = border_lab[~border_plant]
    n_border = len(border_lab)

    bg_strict = np.zeros((sh, sw), dtype=bool)  # confidently background-coloured
    bg_loose = np.zeros((sh, sw), dtype=bool)   # plausibly background (shadowed / gradient)
    if n_border > 0 and len(candidates) >= 30 and len(candidates) >= 0.08 * n_border:
        nonplant_share = len(candidates) / float(n_border)
        if len(candidates) > 4000:
            rng = np.random.default_rng(42)
            candidates = candidates[rng.choice(len(candidates), 4000, replace=False)]
        k = 3 if len(candidates) >= 300 else 1
        cv2.setRNGSeed(42)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        _, labels, centers = cv2.kmeans(candidates, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        labels = labels.ravel()
        flat = lab.reshape(-1, 3)
        for ci in range(k):
            members = candidates[labels == ci]
            share = (len(members) / float(len(candidates))) * nonplant_share
            if share < 0.08 or len(members) < 10:
                continue  # too rare on the border to be the background (could be a lesion at the edge)
            center = centers[ci]
            md = np.linalg.norm(members - center, axis=1)
            thr = float(np.clip(md.mean() + 2.5 * md.std(), 8.0, 22.0))
            dist = np.linalg.norm(flat - center, axis=1).reshape(sh, sw)
            bg_strict |= dist < thr
            bg_loose |= dist < min(2.0 * thr, 35.0)

    # --- B. Keep only background-coloured regions CONNECTED to the border ---
    # (Dark pixels are NOT used as bridges: shadowed leaf tissue would otherwise connect
    #  real lesions to the border. Dark pixels are excluded from damage separately.)
    cand = (bg_strict & ~plant_bool).astype(np.uint8)
    # Break thin bridges (leaf sheen, veins) so lesions enclosed by the leaf stay isolated
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    bg = np.zeros((sh, sw), dtype=bool)
    if n_lbl > 1:
        edge_labels = np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]]))
        edge_labels = edge_labels[edge_labels != 0]
        bg = np.isin(lbl, edge_labels)
        # Large enclosed background pockets (e.g. desk visible between two crossing leaves)
        min_pocket = 0.025 * sh * sw
        for li in range(1, n_lbl):
            if li in edge_labels or stats[li, cv2.CC_STAT_AREA] < min_pocket:
                continue
            bg |= lbl == li

        # Hysteresis growth: extend the background a limited distance into loosely matching
        # pixels (shadow cast by the leaf, lighting gradient on paper/desk).
        grow_zone = (bg_loose & ~plant_bool).astype(np.uint8)
        grown = bg.astype(np.uint8)
        k3 = np.ones((3, 3), np.uint8)
        for _ in range(max(3, int(min(sh, sw) * 0.02))):
            nxt = cv2.dilate(grown, k3) & grow_zone | grown
            if np.array_equal(nxt, grown):
                break
            grown = nxt
        bg = grown > 0

    # Swallow the blended leaf-edge fringe (green+brown blend looks like a brown lesion)
    bg_u8 = bg.astype(np.uint8) * 255
    bg_u8 = cv2.dilate(bg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    bg_u8[plant_bool] = 0
    like_u8 = ((bg_loose & ~plant_bool).astype(np.uint8) * 255) | bg_u8

    if scale < 1.0:
        bg_u8 = cv2.resize(bg_u8, (w, h), interpolation=cv2.INTER_NEAREST)
        like_u8 = cv2.resize(like_u8, (w, h), interpolation=cv2.INTER_NEAREST)
    return bg_u8, like_u8


def _filter_damage_blobs(damage, plant, background, total_pixels, min_dim, background_like=None, saturation=None):
    """
    Keeps only damage blobs that are genuinely part of the leaf blade:
      - large enough to not be sensor noise,
      - surrounded (ring) mostly by plant tissue rather than other non-leaf colours,
      - not mostly bordering the background,
      - not a background-coloured patch (e.g. shadow on the desk) touching the background.
    """
    kept = np.zeros_like(damage)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(damage, connectivity=8)
    if n_lbl <= 1:
        return kept

    min_area = max(10, int(total_pixels * 0.00003))
    r = max(3, int(min_dim * 0.01))
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    H, W = damage.shape[:2]

    order = [i for i in range(1, n_lbl) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    order.sort(key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
    for i in order[:400]:
        x, y, bw, bh = stats[i, :4]
        x1, y1 = max(0, x - r - 1), max(0, y - r - 1)
        x2, y2 = min(W, x + bw + r + 1), min(H, y + bh + r + 1)
        comp = (lbl[y1:y2, x1:x2] == i).astype(np.uint8)
        ring = cv2.dilate(comp, ring_kernel) & (1 - comp)
        ring_px = int(ring.sum())
        if ring_px == 0:
            continue
        ring_bg = int(np.count_nonzero(ring & (background[y1:y2, x1:x2] > 0)))
        ring_plant = int(np.count_nonzero(ring & (plant[y1:y2, x1:x2] > 0)))
        non_bg = ring_px - ring_bg
        plant_ratio = ring_plant / float(non_bg) if non_bg > 0 else 0.0
        bg_ratio = ring_bg / float(ring_px)
        if plant_ratio < 0.25 or bg_ratio > 0.75:
            continue
        if background_like is not None and bg_ratio >= 0.15:
            comp_px = int(comp.sum())
            like_px = int(np.count_nonzero(comp & (background_like[y1:y2, x1:x2] > 0)))
            if comp_px > 0 and like_px / float(comp_px) >= 0.5:
                continue  # shadow / background-coloured patch hugging the leaf edge
        if saturation is not None and bg_ratio >= 0.10:
            if np.median(saturation[y1:y2, x1:x2][comp > 0]) < 30:
                continue  # grey/white achromatic patch touching the background = cast shadow or glare
        kept[y1:y2, x1:x2][comp > 0] = 255
    return kept


def analyze_color(img): # Main color engine | CHANGE: Add 'sensitivity' parameter to adjust ranges dynamically
    """
    Analyze the color of rice to determine health and INFECTED areas.
    Isolates the rice leaf from brown desks, black backgrounds, or white sheets,
    and rejects images that do not contain a genuine rice leaf.
    Returns: (health_score, healthy_mask, infected_mask, growth_stage, bad_background)
    """
    height, width = img.shape[:2]
    total_pixels = height * width
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) # Convert BGR to HSV for easier color math
    
    # --- 1. FIND HEALTHY PLANT COLORS ---
    # Defines what a "Healthy" leaf looks like in terms of Hue, Saturation, and Value.
    lower_green = np.array([30, 40, 35]) # Start of healthy green (accommodates darker/lighter rice leaves)
    upper_green = np.array([90, 255, 255]) # End of healthy green
    green_mask = cv2.inRange(hsv, lower_green, upper_green) # Isolate green pixels
    
    # Healthy Yellow (must be vibrant yellow to represent mature healthy plant tissue)
    lower_yellow = np.array([20, 60, 60]) # Start of vibrant yellow
    upper_yellow = np.array([35, 255, 255]) # End of vibrant yellow
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow) # Isolate yellow pixels
    
    healthy_colors = cv2.bitwise_or(green_mask, yellow_mask) # Combine Green + Yellow into one mask
    plant_pixels = cv2.countNonZero(healthy_colors)

    # --- 1.1 RICE LEAF PRESENCE VALIDATION ---
    # A legitimate rice leaf photograph MUST have detectable plant chlorophyll tissue.
    # If there is practically no green/plant color (< 0.5% of the frame and < 350 pixels),
    # this image is NOT a rice leaf (e.g. empty brown desk, solid black screen, floor, book, pet, etc.).
    if plant_pixels < 350 or (plant_pixels / total_pixels) < 0.005:
        return 0, None, None, "Unknown", "no_leaf"

    # --- 2. FIND SPECIFIC DISEASE DAMAGE COLORS ---
    # Target 'Straw', 'Tan', and 'Necrotic White' specifically.
    
    # Straw/Tan (Common in Blight)
    lower_straw = np.array([10, 20, 80]) # Start of straw | CHANGE: [5, 10, 70] for darker tan spots
    upper_straw = np.array([30, 160, 255]) # End of straw | CHANGE: [35, 180, 255] for broader tan range
    straw_damage = cv2.inRange(hsv, lower_straw, upper_straw) # Isolate straw colors
    
    # Necrotic Brown (Dead tissue). Minimum Value raised to DARK_VALUE_CUTOFF and minimum
    # saturation raised to 40 so black backgrounds and grey shadows are not read as necrosis.
    lower_brown = np.array([0, 40, DARK_VALUE_CUTOFF]) # Start of brown
    upper_brown = np.array([20, 255, 180]) # End of brown | CHANGE: [25, 255, 200] if missing light brown spots
    brown_damage = cv2.inRange(hsv, lower_brown, upper_brown) # Isolate brown colors
    
    # Blight White / Pale Gray (Advanced lesions)
    lower_white = np.array([0, 0, 150]) # Start of pale gray/white | CHANGE: [0, 0, 120] to catch darker grays
    upper_white = np.array([180, 70, 255]) # End of pale gray/white | CHANGE: [180, 50, 255] for pure white only
    white_damage = cv2.inRange(hsv, lower_white, upper_white) # Isolate white colors

    # Rust / Reddish-Orange-Brown Lesions (Characteristic rust color on rice leaves)
    lower_rust = np.array([5, 50, 50]) # Start of reddish-orange rust lesions
    upper_rust = np.array([18, 255, 220]) # End of reddish-orange rust lesions
    rust_damage = cv2.inRange(hsv, lower_rust, upper_rust) # Isolate rust-colored lesion pixels

    # Combine all damage types into one master "unhealthy" mask
    specific_damage = cv2.bitwise_or(straw_damage, brown_damage) # Merge straw and brown
    specific_damage = cv2.bitwise_or(specific_damage, white_damage) # Add white damage
    specific_damage = cv2.bitwise_or(specific_damage, rust_damage) # Add rust reddish-orange lesions

    # Hard rule: pixels that are too dark are shadows / black background, never lesions
    dark_mask = (hsv[..., 2] < DARK_VALUE_CUTOFF).astype(np.uint8) * 255
    specific_damage = cv2.bitwise_and(specific_damage, cv2.bitwise_not(dark_mask))

    # --- 3. INTELLIGENT BACKGROUND SEPARATION & LEAF ISOLATION ---
    # Learn background colours from the border and remove every background-coloured
    # region that is connected to the image edge (brown desk, black cloth, soil, paper...).
    background_mask, background_like = _detect_background(img, healthy_colors)

    plant_clean = cv2.morphologyEx(healthy_colors, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    damage_candidates = cv2.bitwise_and(specific_damage, cv2.bitwise_not(background_mask))
    damage_candidates = cv2.bitwise_and(damage_candidates, cv2.bitwise_not(healthy_colors))
    damage_candidates = cv2.morphologyEx(damage_candidates, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Keep only lesion blobs that are surrounded by real leaf tissue
    kept_damage = _filter_damage_blobs(damage_candidates, plant_clean, background_mask,
                                       total_pixels, min(height, width), background_like, hsv[..., 1])

    fg_candidate = cv2.bitwise_or(plant_clean, kept_damage)
    fg_clean = cv2.morphologyEx(fg_candidate, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    contours, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, None, None, "Unknown", "no_leaf"

    # --- 3.1 STRICT CONTOUR FILTERING ---
    # A contour is only a leaf blade if it is big enough AND mostly made of plant tissue.
    min_contour_area = max(400, int(total_pixels * 0.003))
    valid_leaf_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_contour_area:
            continue
        c_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(c_mask, [cnt], -1, 255, -1)
        filled_px = cv2.countNonZero(c_mask)
        plant_inside = cv2.countNonZero(cv2.bitwise_and(plant_clean, c_mask))
        if plant_inside > 200 and filled_px > 0 and (plant_inside / float(filled_px)) >= 0.30:
            valid_leaf_contours.append((cnt, area, plant_inside))

    if not valid_leaf_contours:
        return 0, None, None, "Unknown", "no_leaf"

    valid_leaf_contours.sort(key=lambda x: x[1], reverse=True)
    main_contour = valid_leaf_contours[0][0]
    main_area = valid_leaf_contours[0][1]

    # --- CONTOUR CHECK FOR IRREGULAR NON-LEAF OBJECTS ---
    hull = cv2.convexHull(main_contour)
    hull_area = cv2.contourArea(hull)
    solidity = float(main_area) / hull_area if hull_area > 0 else 0
    
    perimeter = cv2.arcLength(main_contour, True)
    hull_perimeter = cv2.arcLength(hull, True)
    perimeter_ratio = perimeter / hull_perimeter if hull_perimeter > 0 else 1.0
    
    # Weed check: reject if extremely fragmented/spiky and porous
    if solidity < 0.22 and perimeter_ratio > 4.5:
        return 0, None, None, "Unknown", "complex"

    final_leaf_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(final_leaf_mask, [main_contour], -1, 255, thickness=cv2.FILLED)
    for cnt, area, _ in valid_leaf_contours[1:]:
        if area > 0.10 * main_area:
            cv2.drawContours(final_leaf_mask, [cnt], -1, 255, thickness=cv2.FILLED)

    # Contour filling can re-include background/shadow pockets - strip them out again
    final_leaf_mask = cv2.bitwise_and(final_leaf_mask, cv2.bitwise_not(background_mask))
    final_leaf_mask = cv2.bitwise_and(final_leaf_mask, cv2.bitwise_not(dark_mask))

    # --- 4. IDENTIFY ACTUAL DAMAGE VS HEALTHY ---
    # Only verified lesion blobs strictly inside the isolated leaf boundary count as damage
    final_infected_mask = cv2.bitwise_and(kept_damage, final_leaf_mask)
    # Healthy area is the rest of the leaf
    final_healthy_mask = cv2.bitwise_and(final_leaf_mask, cv2.bitwise_not(final_infected_mask))
    # Final smoothing for cleaner visualization in the UI
    final_infected_mask = cv2.morphologyEx(final_infected_mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

    # --- 5. SCORE & SIZE ANALYSIS ---
    leaf_pixels = cv2.countNonZero(final_leaf_mask)
    if leaf_pixels < 350:
        return 0, None, None, "Unknown", "no_leaf"
    healthy_pixels = cv2.countNonZero(final_healthy_mask)
    
    leaf_ratio = leaf_pixels / total_pixels if total_pixels > 0 else 0
    raw_score = float(healthy_pixels) / leaf_pixels if leaf_pixels > 0 else 0
    health_score = max(min(raw_score, 1.0), 0.05)

    # --- 6. AUTOMATIC GROWTH STAGE DETECTION ---
    yellow_pixels = cv2.countNonZero(cv2.bitwise_and(yellow_mask, final_leaf_mask))
    yellow_ratio = yellow_pixels / leaf_pixels if leaf_pixels > 0 else 0

    growth_stage = "Heading" # Default growth stage assumption
    if yellow_ratio > 0.35: # If more than 35% of the leaf is yellowing (natural maturity)
        growth_stage = "Maturity" # Assign Maturity stage
    elif leaf_ratio < 0.15: # If the leaf is very small relative to the frame
        growth_stage = "Seedling" # Assign Seedling stage
    elif leaf_ratio > 0.4: # If the leaf/plant is large and dense
        growth_stage = "Tillering" # Assign Tillering stage

    bg_pct = 100.0 * cv2.countNonZero(background_mask) / total_pixels
    print(f"Blight Capture - Healthy: {healthy_pixels}, Leaf: {leaf_pixels}, Score: {health_score}, "
          f"Stage: {growth_stage}, Background removed: {bg_pct:.1f}%")
    return health_score, final_healthy_mask, final_infected_mask, growth_stage, None


def extract_lesion_hotspots(infected_mask, max_spots=5):
    """
    Finds prominent lesion contours in the infected mask and computes
    normalized percentage coordinates (x%, y%, w%, h%) guaranteed to land
    directly inside the red highlighted lesion area using distance transforms.
    """
    if infected_mask is None:
        return []
    
    height, width = infected_mask.shape[:2]
    total_pixels = height * width
    if total_pixels == 0:
        return []
        
    contours, _ = cv2.findContours(infected_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(8, int(total_pixels * 0.0001)) # Filter out tiny single-pixel noise
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not valid_contours and len(contours) > 0:
        valid_contours = contours
    
    # Sort largest lesion clusters first
    valid_contours.sort(key=lambda c: cv2.contourArea(c), reverse=True)
    
    hotspots = []
    for idx, cnt in enumerate(valid_contours[:max_spots]):
        x, y, w, h = cv2.boundingRect(cnt)
        c_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(c_mask, [cnt], -1, 255, -1, offset=(-x, -y))
        dist_map = cv2.distanceTransform(c_mask, cv2.DIST_L2, 3)
        _, _, _, max_loc = cv2.minMaxLoc(dist_map)
        
        # Exact lesion coordinate guaranteed to be directly on the red highlighted pixels
        best_x = x + max_loc[0]
        best_y = y + max_loc[1]
        
        center_x = round((float(best_x) / float(width)) * 100, 1)
        center_y = round((float(best_y) / float(height)) * 100, 1)
        w_pct = round((w / float(width)) * 100, 1)
        h_pct = round((h / float(height)) * 100, 1)
        area_px = int(cv2.contourArea(cnt))
        
        hotspots.append({
            "id": idx + 1,
            "x": max(1.0, min(99.0, center_x)),
            "y": max(1.0, min(99.0, center_y)),
            "w": max(w_pct, 2.5),
            "h": max(h_pct, 2.5),
            "area_px": area_px
        })
    return hotspots
