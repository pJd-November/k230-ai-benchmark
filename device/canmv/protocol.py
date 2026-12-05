"""JSON Lines protocol helpers for CanMV MicroPython.

Keep this module limited to APIs available on the board. It intentionally has
no dependency on the PC-side kbench package.
"""

import json


def emit(event_type, **payload):
    record = {"type": event_type}
    record.update(payload)
    print(json.dumps(record))

