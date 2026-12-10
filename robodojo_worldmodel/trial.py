"""Experiment-1-only export; selected original definitions retained."""
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'robocasa_visual'))
import proprio_cli
from proprio_cli_resume import audit_events
from cli_log_audit import validate_success
from physical_feedback_trial import SCHEMA,EXTRACT_SCHEMA,validate_submission,validate_extraction
from predictor import run_prediction
from packets import read,write,CAMERAS

RULES='''You are the tested executable world-model author. You are NOT controlling the robot.
Infer your own useful state variables from initial RGB and exact robot proprioception.
Write reusable Python to predict the external objects' future physical positions under
the supplied robot commands. Do not substitute image pixels for meters.

INPUT: Three calibrated 640x480 RGB views in head, left wrist, right wrist order.
Robot state and camera calibration are known; external object positions, orientations,
contacts, friction and grasp attachment must be inferred. Object IDs/descriptions only
establish identity; you choose the internal state representation. Identical white posts
are named by their initial spatial order and keep their identity throughout the rollout.
No depth, object poses, segmentation, reward, simulator code or numerical object-error
labels are supplied. This is deterministic local dynamics, not policy generation.

COORDINATES: WORLD, meters: x right, y away from the robot, z up.
The camera extrinsic_matrix is camera-to-world in OpenGL convention (x right, y up,
-z forward). Compute p_cam=R^T*(p_world-t), then flip camera y,z to OpenCV before
applying intrinsic_matrix. All robot ee_pose positions use the same world coordinates.
Quaternions in robot readings/commands are [w,x,y,z].

PREDICTOR CONTRACT:
def predict(state, robot_state, actions, query_steps): returns ONE state per query step.
actions is a list of 25 Hz commands. Each has dt_s=0.04 and either both arms' absolute
left/right_ee_pose (7 numbers) or left/right_arm_joint_state (6 joint radians), plus
left/right_ee_joint_state (one normalized gripper value: 1 open, 0 closed).
The native controller interpolates toward targets for 80% of each interval, then holds;
contact and reachability may prevent perfect tracking. Commands are not measured future
robot state. robot_state contains ONLY the initial measured robot state. No new images
or measurements are available inside predict. query step k is AFTER actions[0:k].
def readout(state): returns exactly {object_id: [x,y,z]} for every requested object ID.
The position is the center of the axis-aligned WORLD bounding box of the object's full
visible mesh geometry, including occluded parts; NOT the asset origin, center of mass,
visible-pixel centroid or grasp point. readout must work on the initial state too.

Return state_description, initial_state_json (JSON dictionary encoded as a string),
complete code, state_extraction_instructions, reinitializable_paths, revision_explanation.
The reinitializable_paths are non-overlapping dot-separated dictionary paths of fields
that may be re-estimated from a new scene. Keep learned physical parameters outside
these paths; preserve the JSON shape/types between scenes. Use dictionaries for object
IDs. Include pose and episode flags needed to restart, not only one position coordinate.
Always initialize the returned state for the INITIAL images, not a feedback endpoint.

Runtime allows ordinary functions, arithmetic, loops, containers, math/copy imports,
and these builtins: abs,min,max,sum,len,range,enumerate,zip,sorted,reversed,float,int,str,
bool,dict,list,tuple,set,round,all,any,isinstance,ValueError,TypeError,KeyError,Exception.
No classes, decorators, lambdas, filesystem, network, simulator APIs, private attributes
or dunder names. Single-underscore helper function names ARE allowed. Code <=60000 chars.
There is no interactive Python tool. The harness runs submitted code only afterwards.
No human repairs and no test feedback. Do not hardcode this episode's future positions.
'''


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def call(folder,model,prompt,schema,images):
    if folder.exists():raise FileExistsError('Do not overwrite a generation')
    folder.mkdir(parents=True)
    if model in proprio_cli.MODELS:
        proprio_cli.audit_events=audit_events;client=proprio_cli.CliClient(folder/'model',model,timeout=600)
    else:raise ValueError('This release supports the archived Codex CLI model group only')
    result=client.call('submit',prompt,schema,images)
    if model in proprio_cli.MODELS:
        d=folder/'model/calls/submit';validate_success((d/'events.jsonl').read_text(encoding='utf-8'),(d/'result.json').read_text(encoding='utf-8'))
    write(folder/'response.json',result);return result


def predict(sub,state,packet):
    return run_prediction(sub['code'],state,packet['initial']['robot_state'],packet['actions'],packet['query_steps'],list(packet['objects']))
