import os, sys
import numpy as np

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)
sys.path.append(parent_directory)
from pi_model import PI0WS


def encode_obs(observation):
    input_rgb_arr = [
        observation["observation"]["head_camera"]["rgb"],
        observation["observation"]["right_camera"]["rgb"],
        observation["observation"]["left_camera"]["rgb"],
    ]
    input_state = observation["joint_action"]["vector"]
    return input_rgb_arr, input_state


def get_model(usr_args):
    # Executed actions per inference ("pi0_step"): the paper executes 15 of the 50 predicted actions per inference
    # (deploy_policy.yml: pi0_step: 15); RoboTwin's own policy/pi05 defaults to the full chunk of 50.
    pi0_step = int(usr_args.get("pi0_step", 15))
    print(f"[pi05_ws] executing {pi0_step} of the 50 predicted actions per inference (deploy_policy.yml pi0_step)", flush=True)
    return PI0WS(usr_args.get("host", "127.0.0.1"), usr_args.get("port", 8000), pi0_step)


def eval(TASK_ENV, model, observation):
    if model.observation_window is None:
        instruction = TASK_ENV.get_instruction()
        model.set_language(instruction)
    input_rgb_arr, input_state = encode_obs(observation)
    model.update_observation_window(input_rgb_arr, input_state)
    actions = model.get_action()[: model.pi0_step]
    for action in actions:
        TASK_ENV.take_action(action)
        observation = TASK_ENV.get_obs()
        input_rgb_arr, input_state = encode_obs(observation)
        model.update_observation_window(input_rgb_arr, input_state)


def reset_model(model):
    model.reset_obsrvationwindows()
