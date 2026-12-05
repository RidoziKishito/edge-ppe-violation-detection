from uuid import uuid4

ALERT_SEVERITY = {"NORMAL": 0, "WARNING": 1, "CRITICAL": 2}


class TemporalSmoother:
    """Confirm alert transitions and emit only deduplicated zone events."""

    def __init__(self, required_frames=5, cooldown_seconds=5.0):
        self.required_frames = max(1, required_frames)
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self.zones_status = {}

    def process_alerts(self, current_frame_alerts, timestamp_seconds):
        valid_logs = []
        tracked_zones = set(self.zones_status).union(current_frame_alerts)

        for zone_id in tracked_zones:
            state = self.zones_status.setdefault(
                zone_id,
                {
                    "candidate_level": "NORMAL",
                    "candidate_count": 0,
                    "active_level": "NORMAL",
                    "last_trigger_at": None,
                },
            )
            current = current_frame_alerts.get(zone_id)
            current_level = current["level"] if current else "NORMAL"

            if current_level == state["candidate_level"]:
                state["candidate_count"] += 1
            else:
                state["candidate_level"] = current_level
                state["candidate_count"] = 1

            active_level = state["active_level"]
            if (
                current_level == "CRITICAL"
                and active_level == "WARNING"
            ):
                valid_logs.append(current["log_data"])
                state["active_level"] = "CRITICAL"
                state["last_trigger_at"] = timestamp_seconds
                continue

            if state["candidate_count"] < self.required_frames:
                continue

            if current_level == "NORMAL":
                state["active_level"] = "NORMAL"
                continue

            active_level = state["active_level"]
            is_new_alert = active_level == "NORMAL"
            is_escalation = (
                active_level != "NORMAL"
                and
                ALERT_SEVERITY[current_level] > ALERT_SEVERITY[active_level]
            )
            last_trigger = state["last_trigger_at"]
            cooldown_elapsed = (
                last_trigger is None
                or timestamp_seconds - last_trigger >= self.cooldown_seconds
            )

            if is_escalation or (is_new_alert and cooldown_elapsed):
                valid_logs.append(current["log_data"])
                state["active_level"] = current_level
                state["last_trigger_at"] = timestamp_seconds

        return valid_logs


class WorkerEventEngine:
    """Create deduplicated START/UPDATE/END events per worker and PPE."""

    def __init__(
        self,
        required_frames=5,
        cooldown_seconds=5.0,
        activation_unknown_grace=1,
        zone_confirm_frames=None,
        escalation_cooldown_seconds=None,
    ):
        self.required_frames = max(1, int(required_frames))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.activation_unknown_grace = max(0, int(activation_unknown_grace))
        if zone_confirm_frames is None:
            self.zone_confirm_frames = (
                1 if self.required_frames <= 1 else min(3, self.required_frames)
            )
        else:
            self.zone_confirm_frames = max(1, int(zone_confirm_frames))
        self.escalation_cooldown_seconds = (
            self.cooldown_seconds
            if escalation_cooldown_seconds is None
            else max(0.0, float(escalation_cooldown_seconds))
        )
        self.events = {}

    @staticmethod
    def _signature(observation):
        return (
            observation["alert_level"],
            tuple(zone["id"] for zone in observation.get("active_zones", [])),
            observation.get("ppe_state"),
            observation.get("reason_code"),
        )

    @staticmethod
    def _track_id(record):
        return int(record.get("track_id", -1))

    def _emit(self, state, action, observation, reason_code=None):
        record = dict(observation)
        frame_id = int(record["frame_id"])
        timestamp_ms = int(record.get("timestamp_ms", 0))
        if action == "START":
            state["event_id"] = f"evt_{uuid4().hex}"
            state["start_frame"] = frame_id
            state["start_timestamp_ms"] = timestamp_ms
            record["confirmation_observations"] = self.required_frames
            record["capture_snapshot"] = True
        end_frame = frame_id if action == "END" else None
        duration_ms = max(0, timestamp_ms - state.get("start_timestamp_ms", timestamp_ms))
        record.update(
            event_id=state["event_id"],
            event_action=action,
            event_status="RESOLVED" if action == "END" else "ACTIVE",
            start_frame=state.get("start_frame"),
            end_frame=end_frame,
            duration_ms=duration_ms,
        )
        if reason_code:
            record["reason_code"] = reason_code
        return record

    def _handle_active_signature_change(
        self,
        state,
        observation,
        timestamp_seconds,
        non_escalation_reason=None,
    ):
        """Debounce zone transitions and rate-limit repeated zone escalations."""
        signature = self._signature(observation)
        if signature == state["last_signature"]:
            state["pending_signature"] = None
            state["pending_signature_count"] = 0
            return None

        if signature == state["pending_signature"]:
            state["pending_signature_count"] += 1
        else:
            state["pending_signature"] = signature
            state["pending_signature_count"] = 1

        if state["pending_signature_count"] < self.zone_confirm_frames:
            return None

        state["pending_signature"] = None
        state["pending_signature_count"] = 0
        previous_level = state["last_signature"][0]
        is_escalation = (
            ALERT_SEVERITY.get(observation["alert_level"], 0)
            > ALERT_SEVERITY.get(previous_level, 0)
        )

        if is_escalation:
            last_escalation = state["last_escalation_at"]
            if (
                last_escalation is not None
                and timestamp_seconds - last_escalation
                < self.escalation_cooldown_seconds
            ):
                return None
            state["last_escalation_at"] = timestamp_seconds

        state["last_signature"] = signature
        update = self._emit(
            state,
            "UPDATE",
            observation,
            "ZONE_ESCALATION" if is_escalation else non_escalation_reason,
        )
        update["capture_snapshot"] = is_escalation
        return update

    def process(
        self,
        observations,
        timestamp_seconds,
        active_track_ids=None,
        lost_track_ids=None,
        removed_track_ids=None,
        worker_ppe_states=None,
        worker_contexts=None,
        frame_id=None,
    ):
        active_track_ids = set(active_track_ids or ())
        lost_track_ids = set(lost_track_ids or ())
        removed_track_ids = set(removed_track_ids or ())
        worker_ppe_states = worker_ppe_states or {}
        worker_contexts = worker_contexts or {}
        emitted = []
        keys = set(self.events).union(observations)

        for key in keys:
            current = observations.get(key)
            state = self.events.setdefault(
                key,
                {
                    "candidate_count": 0,
                    "candidate_unknown_count": 0,
                    "clear_count": 0,
                    "active": False,
                    "event_id": None,
                    "last_signature": None,
                    "last_observation": None,
                    "pending_signature": None,
                    "pending_signature_count": 0,
                    "last_escalation_at": None,
                    "cooldown_until": 0.0,
                },
            )

            if current is not None:
                state["clear_count"] = 0
                state["candidate_unknown_count"] = 0
                state["last_observation"] = current
                signature = self._signature(current)
                if state["active"]:
                    update = self._handle_active_signature_change(
                        state, current, timestamp_seconds
                    )
                    if update is not None:
                        emitted.append(update)
                    continue

                if timestamp_seconds < state["cooldown_until"]:
                    state["candidate_count"] = 0
                    continue

                state["candidate_count"] += 1
                if state["candidate_count"] >= self.required_frames:
                    state["active"] = True
                    state["candidate_count"] = 0
                    state["pending_signature"] = None
                    state["pending_signature_count"] = 0
                    state["last_signature"] = signature
                    state["last_escalation_at"] = (
                        timestamp_seconds
                        if current["alert_level"] == "CRITICAL"
                        else None
                    )
                    emitted.append(self._emit(state, "START", current))
                continue

            if not state["active"]:
                last = state["last_observation"]
                if last is None:
                    state["candidate_count"] = 0
                    state["candidate_unknown_count"] = 0
                    continue
                track_id = self._track_id(last)
                ppe_type = last.get("ppe_type")
                observed_state = worker_ppe_states.get(
                    (track_id, ppe_type), "UNKNOWN"
                )
                can_bridge_unknown = (
                    state["candidate_count"] > 0
                    and track_id in active_track_ids
                    and track_id not in removed_track_ids
                    and observed_state == "UNKNOWN"
                    and state["candidate_unknown_count"]
                    < self.activation_unknown_grace
                )
                if can_bridge_unknown:
                    state["candidate_unknown_count"] += 1
                    continue
                # An explicit WORN observation, a removed track, or more than
                # one uncertain inference breaks an unconfirmed violation.
                state["candidate_count"] = 0
                state["candidate_unknown_count"] = 0
                continue

            last = state["last_observation"]
            track_id = self._track_id(last)
            if track_id in lost_track_ids and track_id not in removed_track_ids:
                continue

            if track_id in removed_track_ids:
                reason = "TRACK_ENDED"
            elif track_id in active_track_ids:
                ppe_type = last.get("ppe_type")
                if ppe_type != "zone":
                    observed_state = worker_ppe_states.get(
                        (track_id, ppe_type), "UNKNOWN"
                    )
                    if observed_state == "UNKNOWN":
                        context = worker_contexts.get(track_id)
                        if context:
                            refreshed = dict(last)
                            refreshed.update(
                                frame_id=int(context.get("frame_id", frame_id or last["frame_id"])),
                                timestamp_ms=int(context.get("timestamp_ms", timestamp_seconds * 1000)),
                                bbox=context.get("bbox", last.get("bbox")),
                                active_zones=context.get("active_zones", last.get("active_zones", [])),
                                alert_level=context.get("violation_alert_level", last["alert_level"]),
                            )
                            update = self._handle_active_signature_change(
                                state,
                                refreshed,
                                timestamp_seconds,
                                non_escalation_reason="ZONE_CHANGED",
                            )
                            if update is not None:
                                emitted.append(update)
                            state["last_observation"] = refreshed
                        # A confirmed violation is retained while current PPE
                        # evidence is uncertain. Zone transitions still apply.
                        continue
                    if observed_state != "WORN":
                        # Missing/uncertain evidence must not be interpreted as
                        # proof that the worker restored compliance.
                        continue
                state["clear_count"] += 1
                if state["clear_count"] < self.required_frames:
                    continue
                reason = (
                    "CONDITION_CLEARED"
                    if last.get("ppe_type") == "zone"
                    else "COMPLIANCE_RESTORED"
                )
            else:
                continue

            end_observation = dict(last)
            end_observation["frame_id"] = int(frame_id or last["frame_id"])
            end_observation["timestamp_ms"] = int(timestamp_seconds * 1000)
            emitted.append(self._emit(state, "END", end_observation, reason))
            state["active"] = False
            state["clear_count"] = 0
            state["last_signature"] = None
            state["pending_signature"] = None
            state["pending_signature_count"] = 0
            state["last_escalation_at"] = None
            state["cooldown_until"] = timestamp_seconds + self.cooldown_seconds

        return emitted

    def close_all(self, timestamp_seconds, frame_id, reason_code="RUN_ENDED"):
        """Resolve all active events when a video/run stops."""
        emitted = []
        for state in self.events.values():
            if not state["active"]:
                continue
            observation = dict(state["last_observation"])
            observation["frame_id"] = int(frame_id)
            observation["timestamp_ms"] = int(timestamp_seconds * 1000)
            emitted.append(self._emit(state, "END", observation, reason_code))
            state["active"] = False
        return emitted


def should_run_inference(frame_id, inference_interval):
    interval = max(1, inference_interval)
    return (frame_id - 1) % interval == 0


def should_publish_live_frame(timestamp_seconds, last_published_at, preview_fps):
    if preview_fps <= 0:
        return False
    if last_published_at is None:
        return True
    return timestamp_seconds - last_published_at >= 1.0 / preview_fps
