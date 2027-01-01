"""Wall-clock limits for Nav2 requests, testable with stand-ins for ROS clients."""
import time

REPLY_S = 5.0


class SteadyStart:
    """Require three uninterrupted simulated seconds of fresh TF and lidar."""

    def __init__(self):
        self._since_ns = None
        self.last_issue = "simulated clock did not advance enough"

    def sample(self, now_ns, transform_ns, scan_ns):
        late = []
        for name, stamp in (("odom -> base_link", transform_ns), ("lidar scan", scan_ns)):
            if stamp is None or abs(now_ns - stamp) > 200_000_000:
                late.append(name)
        if late:
            self._since_ns = None
            self.last_issue = "late or missing " + " and ".join(late)
            return False
        if self._since_ns is None or now_ns < self._since_ns:
            self._since_ns = now_ns
        return now_ns - self._since_ns >= 3_000_000_000


def wait_for_active(clients, request, spin, deadline):
    for name, client in clients.items():
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"timed out waiting for {name} to become active")
            if not client.wait_for_service(timeout_sec=min(REPLY_S, remaining)):
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                continue
            future = client.call_async(request)
            spin(future, timeout_sec=min(REPLY_S, remaining))
            if not future.done():
                client.remove_pending_request(future)
                continue
            if future.result().current_state.label == "active":
                break
            time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))


def await_reply(future, spin, operation):
    spin(future, timeout_sec=REPLY_S)
    if not future.done() or future.result() is None:
        raise RuntimeError(f"no Nav2 {operation} reply within {REPLY_S:g} s, goal may still be executing")
    return future.result()


def send_goal(client, goal, spin):
    if not client.wait_for_server(timeout_sec=REPLY_S):
        raise RuntimeError("NavigateToPose action server unavailable")
    return await_reply(client.send_goal_async(goal), spin, "goal acceptance")
