"""Drive the simulated person from true poses, independently of the robot."""
import math


class Walker:
    def __init__(self, walk):
        self.ends = walk["b"], walk["a"]
        self.crossing = walk["crossing"]
        self.trigger_m = walk["trigger_m"]
        self.speed = walk["speed_mps"]
        self.pause = walk["pause_s"]
        self.crossings = walk["crossings"]
        self.crossings_done = 0
        self.started = False
        self.resume_at = 0.0

    def update(self, now, pose, robot_xy):
        """Return body-frame vx, vy and yaw rate at simulated time now."""
        stop = (0.0, 0.0, 0.0)
        if self.crossings_done >= self.crossings:
            return stop
        if not self.started:
            if math.dist(robot_xy, self.crossing) > self.trigger_m:
                return stop
            self.started = True

        x, y, yaw = pose
        target = self.ends[self.crossings_done % 2]
        origin = self.ends[1 - self.crossings_done % 2]
        # Detect passing the endpoint plane even with sideways drift.
        if (target[0] - x) * (target[0] - origin[0]) + (target[1] - y) * (target[1] - origin[1]) <= 1e-9:
            self.crossings_done += 1
            if self.crossings_done == self.crossings:
                return stop
            self.resume_at = now + self.pause
            target = origin

        # Aiming at the far end brings any lateral drift back to the line.
        angle = math.remainder(math.atan2(target[1] - y, target[0] - x) - yaw, math.tau)
        remaining = self.resume_at - now
        if remaining > 1e-9:
            return 0.0, 0.0, angle / remaining
        return self.speed * math.cos(angle), self.speed * math.sin(angle), 0.0
