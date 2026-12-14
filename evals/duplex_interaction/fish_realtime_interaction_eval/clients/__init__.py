"""The real-time client used to run Full-Duplex-Bench through Fish Audio's real-time protocol.

Provider (``fdb.provider`` in a model config):

* ``fish``: Fish Audio Realtime1-Mini, either the hosted Realtime API or a server you run on the open weights;
  24 kHz PCM16 both ways, all server defaults.

``run_session`` streams one input file and returns the time-aligned reply; ``fdb.realtime`` drives whole subsets.
"""

from fish_realtime_interaction_eval.clients.base import (
    FatalRunError,
    Provider,
    QuotaExhausted,
    SessionError,
    SessionSettings,
)
from fish_realtime_interaction_eval.clients.session import PROVIDERS, Pacer, load_input, run_session
from fish_realtime_interaction_eval.clients.timeline import Timeline

__all__ = ["PROVIDERS", "FatalRunError", "Pacer", "Provider", "QuotaExhausted", "SessionError", "SessionSettings",
           "Timeline", "load_input", "run_session"]
