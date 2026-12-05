
"""Record successful ConcordXAI workflow operations."""

from copy import deepcopy


class WorkflowRecorder:
    """Store workflow operations in the order they are completed."""

    def __init__(self):
        self.events = []
        self.is_recording = False

    def start(self):
        """Start a new recording."""
        self.events = []
        self.is_recording = True

    def stop(self):
        """Stop the current recording."""
        self.is_recording = False

    def clear(self):
        """Clear all recorded operations."""
        self.events = []
        self.is_recording = False

    def record(self, action, **details):
        """Record an operation if recording is active."""
        if not self.is_recording:
            return

        event = {
            "action": action,
            "details": deepcopy(details),
        }

        self.events.append(event)

    def get_events(self):
        """Return a copy of the recorded operations."""
        return deepcopy(self.events)
