# Tiny tensorboard callback so the training graphs actually show useful stuff
# (episode length / reward / end speed / crash), not just the SB3 defaults.
from stable_baselines3.common.callbacks import BaseCallback


class TensorboardCallback(BaseCallback):
    """Log per-episode stats to tensorboard when an episode ends."""

    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            # "episode" key is added by Monitor when an episode ends
            if "episode" in info.keys():
                ep_len = info["episode"]["l"]
                ep_rew = info["episode"]["r"]

                self.logger.record("rollout/ep_len", ep_len)
                self.logger.record("rollout/ep_rew", ep_rew)

                if "speed" in info:
                    self.logger.record("rollout/speed_at_end", info["speed"])
                if "crashed" in info:
                    self.logger.record("rollout/crashed", int(info["crashed"]))

        return True
