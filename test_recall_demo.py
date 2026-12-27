from recall_demo import is_trip_cancel, simulated_home
from rover.mission import SimulatedPerson


def test_tagged_keys_need_two_views_for_rover_guidance(tmp_path):
    from dataclasses import replace
    from perception.geometry.camera import Camera, CameraIntrinsics
    from perception.geometry.frames import Pose
    from perception.simulation.render import PlacedMarker, render_view
    from perception.clock import ManualClock
    from perception.config import RoomConfig
    from perception.run import build_runtime
    from perception.simulation import default_room
    from perception.storage import ItemStore
    from assistant.assistant import Assistant
    from rover import Mission, load_room
    from rover.world import DEFAULT_ROOM_FILE

    class EmptyDetector:
        labels = ("keys",)

        def detect(self, frame, camera_name, timestamp):
            return []

    room = default_room()
    point = room.point_on("dining_table", clearance_m=.015)
    optics = CameraIntrinsics.from_fov(1280, 720, 50.)
    cameras = [Camera(name, optics, Pose.look_at(point + [x, .15, .95], point))
               for name, x in (("west", -1.25), ("east", 1.25))]
    config = replace(RoomConfig.load(DEFAULT_ROOM_FILE), cameras={cam.name: cam for cam in cameras})
    marker = PlacedMarker(49, tuple(point[:2]), point[2], 20.)
    frames = {cam.name: render_view(cam, [marker], .06, seed=9) for cam in cameras}
    clock = ManualClock(1_800_000_000.)
    path = tmp_path / "items.sqlite"
    with ItemStore(path, clock=clock) as writer:
        runtime = build_runtime(config, detector=EmptyDetector(), sources={}, store=writer,
                                clock=clock, item_tags=["keys_front_door=49"])
        with ItemStore(path, clock=clock, read_only=True) as reader:
            assistant = Assistant(reader)
            for _ in range(12):
                runtime.pipeline.step({cameras[0].name: frames[cameras[0].name]}, clock.now())
                clock.advance(1.)
            first = assistant.handle("Where are my door keys?")
            assert first.statuses[0].surface_assumed and first.area is None
            for _ in range(8):
                runtime.pipeline.step(frames, clock.now())
                clock.advance(1.)
            answer = assistant.handle("Where are my door keys?")
            assert answer.area is not None and answer.area.item_id == "keys_front_door"
            result = Mission(load_room(), now=clock.now).run(answer.area, (3.2, 2.4))
            assert result.status == "arrived" and "dining table" in result.phrase


def test_transcribed_stop_interrupts_an_active_trip():
    assert not is_trip_cancel("Don't stop")
    with simulated_home(voice=True) as home:
        start = home.xy
        home.ask("Find my glasses")
        _, trip = home.ask("Yes please", keep_going=lambda t: t < 2 or not is_trip_cancel("Stop, please."))
        assert trip.status == "cancelled"
        assert trip.duration_s == 2.0 and home.xy != start
        assert home.xy != trip.goal.xy and trip.phrase is None


def test_clean_frames_without_detections_do_not_renew_coordinates():
    with simulated_home() as home:
        store = home.chat.assistant.store
        observed = store.where_is("glasses_reading").last_seen_at
        home.pipeline.detector.set_objects([])
        home.observe(1)
        assert store.where_is("glasses_reading").last_seen_at == observed


def test_delayed_handoff_expires_even_if_serialized_age_is_small():
    from dataclasses import asdict
    with simulated_home() as home:
        area = asdict(home.chat.handle("where are my glasses").area)
        home.clock.advance(30)
        assert home.mission.run(area, home.xy).status == "refused"


def test_read_only_query_to_rover_and_abstentions():
    with simulated_home() as home:
        response, mission = home.ask("Where are my glasses?")
        assert response.area.surface_name == "dining_table"
        assert mission.status == "arrived" and "dining table" in mission.phrase
        home.observe()
        phone, mission = home.ask("find my phone")
        assert "whose" in phone.text and mission is None
        assert home.ask("find my keys")[1] is None
        home.clock.advance(600)
        reply, mission = home.ask("find my glasses")
        assert "ago" in reply.text and mission is None


def test_voice_requires_confirmation_and_blocked_rover_never_announces_arrival():
    with simulated_home(voice=True) as home:
        question, mission = home.ask("find my glasses")
        assert question.intent.kind == "confirm" and mission is None
        _, mission = home.ask("yes", person=SimulatedPerson(lambda t: home.xy))
        assert mission.status == "blocked" and not mission.phrase
        assert home.ask("yes")[1] is None
