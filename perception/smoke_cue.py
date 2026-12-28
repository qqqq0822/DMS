"""Find a narrow light-colored prop extending from the mouth toward a hand."""
import cv2
import numpy as np


def supports_tip(segment, point, fw, radius):
    """Allow a short occluded gap along the shaft, not across its width."""
    tip, end = segment
    delta = point - tip
    if np.linalg.norm(delta) <= radius * fw:
        return True
    length = np.linalg.norm(tip - end)
    if length < .38 * fw:
        return False
    axis = (tip - end) / length
    gap = delta @ axis
    return 0 < gap <= .39 * fw and np.linalg.norm(delta - gap * axis) <= .09 * fw


def mouth_prop(frame, mouth, face_width, corners=()):
    """Look for two opposing edges with a bright interior and a lip-facing end."""
    if face_width < 70:
        return None
    scale = 180. / face_width
    # Work at a fixed scale so line lengths and widths are independent of zoom.
    transform = np.array([[scale, 0, 180 - mouth[0]*scale],
                          [0, scale, 180 - mouth[1]*scale]], dtype=np.float32)
    crop = cv2.warpAffine(frame, transform, (360, 360), borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(gray)[0]
    if lines is None:
        return None
    lines = lines.reshape(-1, 2, 2)
    lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    lines = lines[(lengths >= 28) & (lengths < 184)]
    if len(lines) < 2:
        return None
    directions = lines[:, 1] - lines[:, 0]
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    pairs = np.argwhere(np.triu(directions @ directions.T < -.993, 1))
    # Keep both sides of a shaft interrupted by the fingers. Endpoints
    # outside the crop are never inferred from the background.
    fragments = []
    for i, j in pairs:
        direction = directions[i]
        normal = np.array([-direction[1], direction[0]])
        edges = lines[[i, j]] - 180
        along = edges @ direction
        across = edges @ normal
        mid = across.mean(axis=1)
        width = abs(mid[0] - mid[1])
        if not 4 <= width <= 17 or abs(mid.mean()) > 40:
            continue
        low, high = along.min(axis=1), along.max(axis=1)
        start, end = max(low), min(high)
        if end - start < max(24, 2.4*width) or max(high) - min(low) < 4*width:
            continue
        ends = np.array([min(low), max(high)])[:, None]*direction + mid.mean()*normal
        radii = np.linalg.norm(ends, axis=1)
        if radii.min() > 116 or radii.max() < 60 or radii.max() > 227:
            continue
        # Reject a line running across the lips or directly above the nose.
        if (min(low) < -12 and max(high) > 12) or abs(ends[radii.argmax(), 0]) < 37:
            continue
        centers = 180 + np.linspace(start, end, 14)[:, None]*direction + mid.mean()*normal
        pixels = centers[:, None, :] + normal * np.array([0, -.87, .87])[None, :, None]*width
        x, y = np.rint(pixels).astype(int).clip(0, 359).transpose(2, 0, 1)
        lum = gray[y, x].astype(float)
        color = crop[y[:, 0], x[:, 0]]
        bright = (lum[:, 0] > 150) & (np.ptp(color, axis=1) < 60)
        if bright.mean() < .65 or np.min(np.median(lum[:, :1] - lum[:, 1:], axis=0)) < 12:
            continue
        fragments.append(ends[radii.argsort()])

    lip_points = [np.zeros(2)] + [(p-mouth)*scale for p in corners]
    best, longest = None, 0.
    for tip, end in fragments:
        if min(np.linalg.norm(tip-p) for p in lip_points) > 68:
            continue
        axis = end-tip
        length = np.linalg.norm(axis)
        axis /= length
        across = np.array([-axis[1], axis[0]])
        for start2, end2 in fragments:
            gap = (start2-end) @ axis
            if not -6 <= gap <= 36 or (end2-end) @ axis <= 0:
                continue
            if max(abs((start2-tip) @ across), abs((end2-tip) @ across)) > 10:
                continue
            end = end2
        length = np.linalg.norm(end-tip)
        if length > longest and np.linalg.norm(end) >= 75:
            best = np.array([tip, end]) / scale + mouth
            longest = length
    return best
