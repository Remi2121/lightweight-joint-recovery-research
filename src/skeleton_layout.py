"""
Shared skeleton-layout constants for the 25-joint Kinect v2 layout
(NTU RGB+D / PKU-MMD), used by both pattern detection and symmetry-based
recovery.

Joint indices (0-indexed, matches src/models/graph.py's BONES list):
  0 SpineBase   1 SpineMid   2 Neck        3 Head        20 SpineShoulder
  4 LShoulder   5 LElbow     6 LWrist      7 LHand       21 LHandTip  22 LThumb
  8 RShoulder   9 RElbow    10 RWrist     11 RHand       23 RHandTip  24 RThumb
 12 LHip       13 LKnee     14 LAnkle     15 LFoot
 16 RHip       17 RKnee     18 RAnkle     19 RFoot
"""

# Mirror pairs: left-joint -> right-joint (and the reverse, added below).
_LEFT_TO_RIGHT = {
    4: 8, 5: 9, 6: 10, 7: 11,
    12: 16, 13: 17, 14: 18, 15: 19,
    21: 23, 22: 24,
}

LEFT_RIGHT_PAIRS_MAP = dict(_LEFT_TO_RIGHT)
LEFT_RIGHT_PAIRS_MAP.update({v: k for k, v in _LEFT_TO_RIGHT.items()})

# Central/unpaired joints -- no mirror partner, symmetry recovery doesn't apply.
CENTER_JOINTS = {0, 1, 2, 3, 20}

# Two reference joints spanning the body's vertical axis, used to estimate
# the sagittal (left-right mirror) plane at a given frame.
SPINE_REF = (0, 20)  # SpineBase, SpineShoulder

LIMBS = {
    "left_arm": [4, 5, 6, 7, 21, 22],
    "right_arm": [8, 9, 10, 11, 23, 24],
    "left_leg": [12, 13, 14, 15],
    "right_leg": [16, 17, 18, 19],
}

JOINT_TO_LIMB = {j: name for name, joints in LIMBS.items() for j in joints}

# Index-order joint names, matching the docstring above and
# dashboard/index.html's own JOINT_NAMES list (kept in sync by hand --
# this is the single source of truth for the Python side).
JOINT_NAMES = [
    'SpineBase', 'SpineMid', 'Neck', 'Head', 'LShoulder', 'LElbow', 'LWrist', 'LHand',
    'RShoulder', 'RElbow', 'RWrist', 'RHand', 'LHip', 'LKnee', 'LAnkle', 'LFoot',
    'RHip', 'RKnee', 'RAnkle', 'RFoot', 'SpineShoulder', 'LHandTip', 'LThumb', 'RHandTip', 'RThumb',
]
