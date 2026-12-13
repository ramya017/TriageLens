
def assess_rotation(left_clavicle, right_clavicle, spinal_midline):
    """
    Assess rotation using the distances between
    clavicle medial ends and the spinal midline.

    All inputs represent horizontal pixel coordinates.
    """

    if left_clavicle is None or right_clavicle is None:
        raise ValueError("Both clavicle positions are required")

    if spinal_midline is None:
        raise ValueError("Spinal midline position is required")

    left_distance = abs(left_clavicle - spinal_midline)
    right_distance = abs(right_clavicle - spinal_midline)

    distance_difference = abs(left_distance - right_distance)

    return {
        "left_distance": float(left_distance),
        "right_distance": float(right_distance),
        "distance_difference": float(distance_difference)
    }
