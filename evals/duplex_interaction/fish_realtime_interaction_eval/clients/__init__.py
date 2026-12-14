"""Real-time speech API clients used to run Full-Duplex-Bench through hosted APIs and self-hosted real-time servers.

Providers (``fdb.provider`` in a model config):

* ``openai``: OpenAI GA Realtime (GPT-Realtime), 24 kHz PCM16 both ways, voice ``alloy``, everything else default.
* ``higgs``: Higgs Realtime, 16 kHz in / 24 kHz out, server VAD at its defaults, reasoning on or off.
* ``fish``: Fish Audio's Realtime API (Realtime1-Mini), 24 kHz both ways, all defaults.
* ``moss``: MOSS-Live's own protocol (binary audio frames), 16 kHz in / 24 kHz out, no delegation.
* ``sophon``: the Sophon-Realtime v2 gateway of the model package, 16 kHz in / 24 kHz out, no authentication.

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
