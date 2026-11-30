"""RoboTwin policy adapter that talks to an openpi policy server over websocket (PyTorch policy from this fork;
the PI05_FUSION* env vars live in the SERVER process). Observation encoding mirrors policy/pi05/pi_model.py exactly."""
import numpy as np
from openpi_client import websocket_client_policy as _wcp


class PI0WS:
    def __init__(self, host, port, pi0_step):
        self.policy = _wcp.WebsocketClientPolicy(host=host, port=int(port))
        meta = self.policy.get_server_metadata()
        print(f"connected to openpi server {host}:{port} metadata={meta}")
        self.observation_window = None
        self.instruction = None
        self.pi0_step = int(pi0_step)

    def set_language(self, instruction):
        self.instruction = instruction
        print(f"successfully set instruction:{instruction}")

    def update_observation_window(self, img_arr, state):
        img_front, img_right, img_left = img_arr[0], img_arr[1], img_arr[2]
        # same layout as policy/pi05/pi_model.py: CHW uint8 per camera, 14-d joint state
        self.observation_window = {
            "state": np.asarray(state, dtype=np.float32),
            "images": {
                "cam_high": np.transpose(img_front, (2, 0, 1)),
                "cam_left_wrist": np.transpose(img_left, (2, 0, 1)),
                "cam_right_wrist": np.transpose(img_right, (2, 0, 1)),
            },
            "prompt": self.instruction,
        }

    def get_action(self):
        assert self.observation_window is not None, "update observation_window first!"
        return np.asarray(self.policy.infer(self.observation_window)["actions"])

    def reset_obsrvationwindows(self):
        self.instruction = None
        self.observation_window = None
        print("successfully unset obs and language intruction")
