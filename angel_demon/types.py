"""Shared type aliases used across the experiment package."""

from typing import List, Tuple


# A state is the full A/D history prefix, e.g. "", "A", "AAAD".
State = str

# A trajectory is the list of prefixes visited during one episode.
Trajectory = List[State]

# One plotted/recorded metric point:
# (episode, weighted_rms_error, explained_variance, visited_states)
CurvePoint = Tuple[int, float, float, int]

# Diagnostic metric point with subgroup errors:
# (episode, total_rms, all_a_rms, d_containing_rms, explained_variance, visited_states)
DiagnosticPoint = Tuple[int, float, float, float, float, int]
