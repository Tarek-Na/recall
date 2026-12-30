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
    # Isolate the person timeout from random detection misses during the wait.
    with simulated_home(voice=True, perfect=True) as home:
        question, mission = home.ask("find my glasses")
        assert question.intent.kind == "confirm" and mission is None
        _, mission = home.ask("yes", person=SimulatedPerson(lambda t: home.xy))
        assert mission.status == "blocked" and not mission.phrase
        assert home.ask("yes")[1] is None


def test_motion_stops_on_first_displaced_observation_before_storage_sets_a_new_position():
    from perception.simulation import default_room

    with simulated_home() as home:
        detector = home.pipeline.detector
        detector.perfect = True
        destination = default_room().point_on("coffee_table", .85, .5)
        start = home.clock.now()

        def move_remote(t):
            if t == 2:
                detector.move("remote", destination)
            return True

        _, trip = home.ask("Find the TV remote", keep_going=move_remote)
        assert trip.status == "target_lost" and "moved" in trip.reason
        assert trip.duration_s == 2 and home.clock.now() == start + 2
        assert home.xy == trip.trajectory[-1][1:] and home.xy != trip.goal.xy
        assert trip.phrase is None
        home.observe(4)
        reply = home.chat.handle("Find the TV remote")
        assert reply.area is not None and abs(reply.area.centre_xy[0] - destination[0]) < .1


def test_a_single_camera_cannot_authorize_arrival():
    with simulated_home() as home:
        home.pipeline.detector.perfect = True
        area = home.chat.handle("Find the TV remote").area
        arrival = home.mission.run(area, home.xy).duration_s

        def lose_views(t):
            if t >= arrival - home.mission.config.dt_s:
                for name in list(home.frames)[1:]:
                    home.frames[name] = None
            return True

        _, trip = home.ask("Find the TV remote", keep_going=lose_views)
        assert trip.status == "target_lost" and trip.duration_s == arrival
        assert trip.phrase is None


def test_camera_outage_while_waiting_stops_motion_without_declaring_disappearance():
    with simulated_home() as home:
        home.pipeline.detector.perfect = True

        def unplug(t):
            if t == 1:
                home.frames = dict.fromkeys(home.frames)
            return True

        _, trip = home.ask("Find the TV remote", keep_going=unplug,
                           person=SimulatedPerson(lambda t: home.xy))
        assert trip.status == "target_lost" and trip.duration_s == 1
        assert trip.phrase is None and trip.waited_s > 0
        assert home.chat.assistant.store.where_is("remote_tv").disappeared_at is None


def test_identical_phones_cannot_claim_the_same_registered_identity():
    import numpy as np
    from perception.detection import SceneObject
    from perception.simulation import default_room

    room = default_room()
    appearance = np.ones(128)
    phones = [
        SceneObject("first", "phone", room.point_on("dining_table"), .15, appearance),
        SceneObject("second", "phone", room.point_on("coffee_table"), .15, appearance),
    ]
    with simulated_home(objects=phones, references={"phone_mobile": appearance}, perfect=True) as home:
        answer, trip = home.ask("Where is my phone?")
        assert answer.area is None and trip is None
        assert home.pipeline.tracker.track_for_item("phone_mobile") is None
        assert len(answer.statuses[0].unidentified_sightings) == 2
        home.pipeline.detector.remove("first")
        home.observe(1)
        assert home.pipeline.tracker.track_for_item("phone_mobile") is None
        assert home.ask("Find my phone")[1] is None


def test_missed_detection_pauses_the_rover_until_a_fresh_pair_returns():
    with simulated_home(perfect=True) as home:
        detector = home.pipeline.detector
        objects = detector.objects

        def miss_one_sweep(t):
            if t == 2:
                detector.set_objects([])
            if t == 3:
                detector.set_objects(objects)
            return True

        _, trip = home.ask("Find the TV remote", keep_going=miss_one_sweep)
        assert trip.status == "arrived" and trip.phrase
        assert len({(x, y) for time, x, y in trip.trajectory if 2 <= time <= 3}) == 1
        assert abs(trip.waited_s - 1) < 1e-6


def test_missing_item_times_out_in_place():
    with simulated_home(perfect=True) as home:
        def remove(t):
            if t == 2:
                home.pipeline.detector.remove("remote")
            return True

        _, trip = home.ask("Find the TV remote", keep_going=remove)
        assert trip.status == "target_lost" and trip.duration_s <= 4
        assert trip.phrase is None and home.xy == trip.trajectory[20][1:]


def test_two_adjacent_views_allow_guidance_but_single_camera_repeats_do_not():
    for alternate in (True, False):
        with simulated_home(perfect=True) as home:
            detector = home.pipeline.detector
            detect = detector.detect
            started = home.clock.now()
            names = list(home.frames)

            def one_view(frame, name, timestamp):
                elapsed = timestamp - started
                index = int(elapsed * 2) % 2 if alternate else 0
                if elapsed < 2 or name == names[index]:
                    return detect(frame, name, timestamp)
                return []

            detector.detect = one_view
            _, trip = home.ask("Find the TV remote")
            if alternate:
                assert trip.status == "arrived" and trip.phrase
                assert trip.waited_s > 0
            else:
                assert trip.status == "target_lost" and trip.phrase is None


def test_single_views_cannot_be_combined_across_an_expired_window():
    with simulated_home(perfect=True) as home:
        detector = home.pipeline.detector
        detect = detector.detect
        started = home.clock.now()
        first, second = list(home.frames)[:2]

        def separated_views(frame, name, timestamp):
            elapsed = timestamp - started
            if (elapsed, name) in ((0., first), (1.5, second)):
                return detect(frame, name, timestamp)
            return []

        detector.detect = separated_views
        _, trip = home.ask("Find the TV remote")
        assert trip.status == "target_lost" and trip.phrase is None
        assert trip.duration_s == 2 and home.xy == trip.trajectory[0][1:]


def test_a_second_remote_with_two_views_stops_the_trip():
    from perception.detection import SceneObject
    from perception.simulation import default_room

    with simulated_home(perfect=True) as home:
        detector = home.pipeline.detector

        def introduce_second_remote(t):
            if t == 2:
                detector.objects.append(SceneObject(
                    "other", "remote", default_room().point_on("sideboard"), .16))
            return True

        _, trip = home.ask("Find the TV remote", keep_going=introduce_second_remote)
        assert trip.status == "target_lost" and trip.duration_s == 2
        assert "which item" in trip.reason and trip.phrase is None
