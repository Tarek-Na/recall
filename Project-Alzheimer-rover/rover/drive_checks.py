"""Ground-truth checks shared by the simulated trip and benchmark."""
import math

CORRECT_DISTANCE_M = 1.0
CORRECT_BEARING_DEG = 30.0
# Half the robot's width is 0.085 m. Use the same contact rule as for furniture.
CONTACT_CENTRE_M = 0.095


def box_distance(x, y, box):
    """Distance from a point to a turned rectangle on the floor, zero inside."""
    bx, by, half_x, half_y, yaw = box
    dx, dy = x - bx, y - by
    along = abs(dx * math.cos(yaw) + dy * math.sin(yaw)) - half_x
    across = abs(-dx * math.sin(yaw) + dy * math.cos(yaw)) - half_y
    return math.hypot(max(along, 0.0), max(across, 0.0))


def box_clearance(x, y, boxes):
    return min((box_distance(x, y, box) for box in boxes), default=math.inf)


def item_error(pose, centre):
    x, y, yaw = pose
    tx, ty = centre
    distance = math.dist((x, y), centre)
    bearing = abs(math.degrees(math.remainder(math.atan2(ty - y, tx - x) - yaw, math.tau)))
    return distance, bearing


def near_item(distance, bearing):
    return distance <= CORRECT_DISTANCE_M and bearing <= CORRECT_BEARING_DEG
