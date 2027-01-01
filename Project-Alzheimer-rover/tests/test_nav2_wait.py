from types import SimpleNamespace

import pytest

from rover import nav2_wait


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
