"""ContactHack: contact tasks where success is hidden from the camera.

MuJoCo physics with FOTS tactile rendering; learned judges, best-of-N selection, attacks, PPO and
failure mining on top. Every stage is deterministic and resumable.
"""
__version__ = "0.3.0"
TASKS = ("latch", "peg", "grasp")
N_OBJECTS = 256
