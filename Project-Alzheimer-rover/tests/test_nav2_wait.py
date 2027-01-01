from types import SimpleNamespace

import pytest

from rover import nav2_wait


def test_steady_start_requires_three_simulated_seconds():
    check = nav2_wait.SteadyStart()
    for now in range(1_000_000_000, 4_000_000_000, 100_000_000):
        assert not check.sample(now, now - 200_000_000, now)
    assert not check.sample(3_999_999_999, 3_999_999_999, 3_999_999_999)
    assert check.sample(4_000_000_000, 4_000_000_000, 3_800_000_000)


@pytest.mark.parametrize("transform, scan, late", [
    (3_799_999_999, 4_000_000_000, "odom -> base_link"),
    (4_000_000_000, 3_500_000_000, "lidar scan"),
    (None, 4_000_000_000, "odom -> base_link"),
    (4_000_000_000, None, "lidar scan"),
    (None, None, "odom -> base_link and lidar scan"),
])
def test_steady_start_restarts_after_one_late_or_missing_sample(transform, scan, late):
    check = nav2_wait.SteadyStart()
    assert not check.sample(1_000_000_000, 1_000_000_000, 1_000_000_000)
    assert not check.sample(4_000_000_000, transform, scan)
    for now in range(4_100_000_000, 7_100_000_000, 100_000_000):
        assert not check.sample(now, now, now)
    assert late in check.last_issue
    assert check.sample(7_100_000_000, 7_100_000_000, 7_100_000_000)


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)

    def advance(seconds):
        clock.now += seconds

    def spin(future, timeout_sec):
        if future.result() is None:
            advance(timeout_sec)

    clock.spin = spin
    monkeypatch.setattr(nav2_wait, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=advance))
    return clock


class Client:
    def __init__(self, *states):
        self.states = iter(states)
        self.pending = None
        self.calls = 0

    def wait_for_service(self, timeout_sec):
        return True

    def call_async(self, request):
        assert self.pending is None
        self.calls += 1
        state = next(self.states, "inactive")
        if state is None:
            self.pending = SimpleNamespace(done=lambda: False, result=lambda: None)
            return self.pending
        response = SimpleNamespace(current_state=SimpleNamespace(label=state))
        return SimpleNamespace(done=lambda: True, result=lambda: response)

    def remove_pending_request(self, future):
        assert future is self.pending
        self.pending = None


def test_lost_reply_then_both_active(clock):
    map_server = Client(None, "active")
    navigator = Client("inactive", "active")
    nav2_wait.wait_for_active({"map_server": map_server, "bt_navigator": navigator},
                              object(), clock.spin, deadline=60)
    assert map_server.calls == navigator.calls == 2
    assert 5 <= clock.now < 60


def test_never_active_shares_deadline(clock):
    map_server = Client(None, "active")
    navigator = Client()
    with pytest.raises(RuntimeError, match="bt_navigator"):
        nav2_wait.wait_for_active({"map_server": map_server, "bt_navigator": navigator},
                                  object(), clock.spin, deadline=60)
    assert clock.now == 60
    assert navigator.calls > 1


def test_lost_goal_reply_is_never_retried(clock):
    client = Client(None)
    client.wait_for_server = client.wait_for_service
    client.send_goal_async = client.call_async
    with pytest.raises(RuntimeError, match="may still be executing"):
        nav2_wait.send_goal(client, object(), clock.spin)
    assert client.calls == 1
    assert clock.now == 5


@pytest.mark.parametrize("operation", ["cancellation", "result after cancellation"])
def test_lost_cancellation_or_result_reply_fails_trip(clock, operation):
    future = Client(None).call_async(object())
    with pytest.raises(RuntimeError, match=operation):
        nav2_wait.await_reply(future, clock.spin, operation)
    assert clock.now == 5
