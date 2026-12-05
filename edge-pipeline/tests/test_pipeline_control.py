import os
import sys
import unittest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline_control import (
    TemporalSmoother,
    WorkerEventEngine,
    should_publish_live_frame,
    should_run_inference,
)


def alert(level, marker):
    return {
        "Z01": {
            "level": level,
            "log_data": {"alert_level": level, "marker": marker},
        }
    }


class TestTemporalSmoother(unittest.TestCase):
    def test_sustained_alert_emits_once(self):
        smoother = TemporalSmoother(required_frames=2, cooldown_seconds=5)

        self.assertEqual(smoother.process_alerts(alert("WARNING", 1), 0), [])
        emitted = smoother.process_alerts(alert("WARNING", 2), 1)
        self.assertEqual([item["marker"] for item in emitted], [2])

        self.assertEqual(smoother.process_alerts(alert("WARNING", 3), 2), [])
        self.assertEqual(smoother.process_alerts(alert("WARNING", 4), 10), [])

    def test_escalation_emits_immediately(self):
        smoother = TemporalSmoother(required_frames=2, cooldown_seconds=5)
        smoother.process_alerts(alert("WARNING", 1), 0)
        smoother.process_alerts(alert("WARNING", 2), 1)

        emitted = smoother.process_alerts(alert("CRITICAL", 3), 2)
        self.assertEqual([item["marker"] for item in emitted], [3])

    def test_normal_reset_rearms_after_cooldown(self):
        smoother = TemporalSmoother(required_frames=2, cooldown_seconds=5)
        smoother.process_alerts(alert("WARNING", 1), 0)
        smoother.process_alerts(alert("WARNING", 2), 1)

        smoother.process_alerts({}, 2)
        smoother.process_alerts({}, 3)

        self.assertEqual(smoother.process_alerts(alert("WARNING", 4), 4), [])
        self.assertEqual(smoother.process_alerts(alert("WARNING", 5), 4.5), [])
        emitted = smoother.process_alerts(alert("WARNING", 6), 6)
        self.assertEqual([item["marker"] for item in emitted], [6])


class TestInferenceSchedule(unittest.TestCase):
    def test_interval_three_runs_first_and_every_third_frame(self):
        scheduled = [
            frame_id
            for frame_id in range(1, 9)
            if should_run_inference(frame_id, 3)
        ]
        self.assertEqual(scheduled, [1, 4, 7])

    def test_non_positive_interval_falls_back_to_every_frame(self):
        self.assertTrue(all(should_run_inference(frame_id, 0) for frame_id in range(1, 5)))

    def test_live_preview_schedule_is_rate_limited(self):
        self.assertTrue(should_publish_live_frame(0.0, None, 10))
        self.assertFalse(should_publish_live_frame(0.05, 0.0, 10))
        self.assertTrue(should_publish_live_frame(0.1, 0.0, 10))
        self.assertFalse(should_publish_live_frame(1.0, None, 0))


def worker_observation(track_id=7, ppe_type="helmet", level="WARNING", frame_id=1):
    key = f"cam/run/{track_id}/{ppe_type}/NOT_WORN"
    return key, {
        "event_key": key,
        "camera_id": "cam",
        "run_id": "run",
        "frame_id": frame_id,
        "timestamp_ms": frame_id * 100,
        "track_id": track_id,
        "worker_key": f"cam/run/{track_id}",
        "active_zones": [],
        "alert_level": level,
        "violations": [f"no_{ppe_type}"],
        "conf": 0.9,
        "bbox": [0, 0, 100, 200],
        "ppe_type": ppe_type,
        "ppe_state": "NOT_WORN",
        "association_method": "CENTER_CONTAINMENT",
        "association_confidence": 0.9,
        "visibility": "VISIBLE",
        "reason_code": "NEGATIVE_LABEL_DETECTED",
    }


class TestWorkerEventEngine(unittest.TestCase):
    def test_two_workers_in_same_zone_remain_separate(self):
        engine = WorkerEventEngine(required_frames=1, cooldown_seconds=0)
        key_1, item_1 = worker_observation(track_id=1)
        key_2, item_2 = worker_observation(track_id=2)
        emitted = engine.process(
            {key_1: item_1, key_2: item_2},
            0.1,
            active_track_ids={1, 2},
        )
        self.assertEqual(len(emitted), 2)
        self.assertEqual({item["track_id"] for item in emitted}, {1, 2})
        self.assertTrue(all(item["event_action"] == "START" for item in emitted))

    def test_lost_track_does_not_end_or_duplicate_event(self):
        engine = WorkerEventEngine(required_frames=1, cooldown_seconds=0)
        key, item = worker_observation()
        started = engine.process({key: item}, 0.1, active_track_ids={7})
        self.assertEqual(started[0]["event_action"], "START")

        self.assertEqual(
            engine.process({}, 0.2, lost_track_ids={7}),
            [],
        )
        item["frame_id"] = 3
        item["timestamp_ms"] = 300
        self.assertEqual(
            engine.process({key: item}, 0.3, active_track_ids={7}),
            [],
        )

    def test_removed_track_ends_event(self):
        engine = WorkerEventEngine(required_frames=1, cooldown_seconds=0)
        key, item = worker_observation()
        engine.process({key: item}, 0.1, active_track_ids={7})
        ended = engine.process({}, 0.2, removed_track_ids={7})
        self.assertEqual(ended[0]["event_action"], "END")
        self.assertEqual(ended[0]["reason_code"], "TRACK_ENDED")

    def test_compliance_restored_ends_after_required_frames(self):
        engine = WorkerEventEngine(required_frames=2, cooldown_seconds=0)
        key, item = worker_observation(frame_id=1)
        engine.process({key: item}, 0.1, active_track_ids={7})
        started = engine.process({key: item}, 0.2, active_track_ids={7})
        self.assertEqual(started[0]["event_action"], "START")
        restored = {(7, "helmet"): "WORN"}
        self.assertEqual(
            engine.process(
                {}, 0.3, active_track_ids={7}, worker_ppe_states=restored
            ),
            [],
        )
        ended = engine.process(
            {}, 0.4, active_track_ids={7}, worker_ppe_states=restored
        )
        self.assertEqual(ended[0]["reason_code"], "COMPLIANCE_RESTORED")

    def test_unknown_ppe_does_not_end_active_event(self):
        engine = WorkerEventEngine(required_frames=1, cooldown_seconds=0)
        key, item = worker_observation()
        engine.process({key: item}, 0.1, active_track_ids={7})
        emitted = engine.process(
            {},
            0.2,
            active_track_ids={7},
            worker_ppe_states={(7, "helmet"): "UNKNOWN"},
        )
        self.assertEqual(emitted, [])
        self.assertTrue(engine.events[key]["active"])

    def test_one_unknown_observation_does_not_break_activation(self):
        engine = WorkerEventEngine(
            required_frames=3,
            cooldown_seconds=0,
            activation_unknown_grace=1,
        )
        key, item = worker_observation(frame_id=1)
        self.assertEqual(
            engine.process({key: item}, 0.1, active_track_ids={7}), []
        )
        self.assertEqual(
            engine.process(
                {},
                0.2,
                active_track_ids={7},
                worker_ppe_states={(7, "helmet"): "UNKNOWN"},
            ),
            [],
        )
        item["frame_id"] = 3
        item["timestamp_ms"] = 300
        self.assertEqual(
            engine.process({key: item}, 0.3, active_track_ids={7}), []
        )
        item["frame_id"] = 4
        item["timestamp_ms"] = 400
        emitted = engine.process({key: item}, 0.4, active_track_ids={7})
        self.assertEqual(emitted[0]["event_action"], "START")
        self.assertEqual(emitted[0]["confirmation_observations"], 3)

    def test_worn_observation_resets_unconfirmed_violation(self):
        engine = WorkerEventEngine(required_frames=2, cooldown_seconds=0)
        key, item = worker_observation(frame_id=1)
        engine.process({key: item}, 0.1, active_track_ids={7})
        engine.process(
            {},
            0.2,
            active_track_ids={7},
            worker_ppe_states={(7, "helmet"): "WORN"},
        )
        self.assertEqual(
            engine.process({key: item}, 0.3, active_track_ids={7}), []
        )

    def test_confirmed_violation_escalates_when_worker_enters_danger_zone(self):
        engine = WorkerEventEngine(required_frames=1, cooldown_seconds=0)
        key, item = worker_observation(frame_id=1)
        started = engine.process({key: item}, 0.1, active_track_ids={7})
        self.assertEqual(started[0]["alert_level"], "WARNING")
        self.assertTrue(started[0]["capture_snapshot"])

        danger_zone = {
            "id": "Z01",
            "name": "Lifting area",
            "type": "danger_zone",
        }
        escalated = engine.process(
            {},
            0.2,
            active_track_ids={7},
            worker_ppe_states={(7, "helmet"): "UNKNOWN"},
            worker_contexts={
                7: {
                    "frame_id": 2,
                    "timestamp_ms": 200,
                    "bbox": [5, 5, 105, 205],
                    "active_zones": [danger_zone],
                    "violation_alert_level": "CRITICAL",
                }
            },
            frame_id=2,
        )
        self.assertEqual(len(escalated), 1)
        self.assertEqual(escalated[0]["event_action"], "UPDATE")
        self.assertEqual(escalated[0]["reason_code"], "ZONE_ESCALATION")
        self.assertEqual(escalated[0]["alert_level"], "CRITICAL")
        self.assertTrue(escalated[0]["capture_snapshot"])

    def test_zone_escalation_requires_confirmation_frames_when_smoothing_enabled(self):
        engine = WorkerEventEngine(required_frames=5, cooldown_seconds=5.0)
        key, item = worker_observation(frame_id=1)
        for frame_id in range(1, 5):
            item = {**item, "frame_id": frame_id, "timestamp_ms": frame_id * 100}
            self.assertEqual(engine.process({key: item}, frame_id * 0.1, active_track_ids={7}), [])
        item = {**item, "frame_id": 5, "timestamp_ms": 500}
        started = engine.process({key: item}, 0.5, active_track_ids={7})
        self.assertEqual(started[0]["event_action"], "START")
        self.assertEqual(started[0]["alert_level"], "WARNING")

        danger_zone = {"id": "Z01", "name": "Lifting area", "type": "danger_zone"}
        zone_item = {
            **item,
            "active_zones": [danger_zone],
            "alert_level": "CRITICAL",
        }
        # Two frames of edge jitter inside zone, then step out -> no escalation emitted.
        for frame_id in (6, 7):
            emitted = engine.process(
                {key: {**zone_item, "frame_id": frame_id, "timestamp_ms": frame_id * 100}},
                frame_id * 0.1,
                active_track_ids={7},
            )
            self.assertEqual(emitted, [])
        emitted = engine.process(
            {key: {**item, "frame_id": 8, "timestamp_ms": 800}},
            0.8,
            active_track_ids={7},
        )
        self.assertEqual(emitted, [])

        # Three consecutive observations inside danger_zone confirm ZONE_ESCALATION.
        for frame_id in (9, 10):
            self.assertEqual(
                engine.process(
                    {key: {**zone_item, "frame_id": frame_id, "timestamp_ms": frame_id * 100}},
                    frame_id * 0.1,
                    active_track_ids={7},
                ),
                [],
            )
        escalated = engine.process(
            {key: {**zone_item, "frame_id": 11, "timestamp_ms": 1100}},
            1.1,
            active_track_ids={7},
        )
        self.assertEqual(len(escalated), 1)
        self.assertEqual(escalated[0]["reason_code"], "ZONE_ESCALATION")
        self.assertEqual(escalated[0]["alert_level"], "CRITICAL")

    def test_zone_escalation_respects_cooldown_and_rearms_after_elapsed(self):
        engine = WorkerEventEngine(
            required_frames=2,
            cooldown_seconds=5.0,
            zone_confirm_frames=2,
            escalation_cooldown_seconds=5.0,
        )
        key, base = worker_observation(frame_id=1)
        engine.process({key: base}, 0.1, active_track_ids={7})
        engine.process({key: {**base, "frame_id": 2}}, 0.2, active_track_ids={7})

        danger_zone = {"id": "Z01", "name": "Lifting area", "type": "danger_zone"}
        in_zone = {**base, "active_zones": [danger_zone], "alert_level": "CRITICAL"}

        # Confirm first escalation at t=2.0.
        self.assertEqual(engine.process({key: in_zone}, 1.9, active_track_ids={7}), [])
        first_esc = engine.process({key: in_zone}, 2.0, active_track_ids={7})
        self.assertEqual(len(first_esc), 1)
        self.assertEqual(first_esc[0]["reason_code"], "ZONE_ESCALATION")

        # Step out and re-enter within cooldown (t=3.5..4.2 < 7.0) -> suppressed.
        self.assertEqual(engine.process({key: base}, 3.0, active_track_ids={7}), [])
        deescalated = engine.process({key: base}, 3.2, active_track_ids={7})
        self.assertEqual(len(deescalated), 1)
        self.assertEqual(deescalated[0]["alert_level"], "WARNING")

        self.assertEqual(engine.process({key: in_zone}, 4.0, active_track_ids={7}), [])
        suppressed = engine.process({key: in_zone}, 4.2, active_track_ids={7})
        self.assertEqual(suppressed, [])

        # Step out again and re-enter after cooldown (t=8.0 >= 7.0) -> escalates again.
        self.assertEqual(engine.process({key: base}, 7.0, active_track_ids={7}), [])
        self.assertEqual(engine.process({key: base}, 7.2, active_track_ids={7}), [])
        self.assertEqual(engine.process({key: in_zone}, 7.8, active_track_ids={7}), [])
        rearmed = engine.process({key: in_zone}, 8.0, active_track_ids={7})
        self.assertEqual(len(rearmed), 1)
        self.assertEqual(rearmed[0]["reason_code"], "ZONE_ESCALATION")

    def test_display_roi_blending_handles_edge_coordinates(self):
        import numpy as np
        import display

        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        state = {
            "track_id": 1,
            "person": {
                "box": (-10, -5, 155, 118),
                "confidence": 0.9,
                "foot_point": (72, 118),
            },
            "ppe": {
                "helmet": {"state": "WORN", "confidence": 0.85},
                "vest": {"state": "NOT_WORN", "confidence": 0.75},
            },
        }
        display.draw_worker_card(frame, state, "CRITICAL")
        display.draw_debug_detections(
            frame,
            [{"box": (-5, 0, 50, 90), "conf": 0.8, "class_name": "Person"}],
            [{"box": (140, 2, 170, 30), "conf": 0.7, "class_name": "helmet"}],
        )
        self.assertGreater(int(frame.sum()), 0)


if __name__ == "__main__":
    unittest.main()
