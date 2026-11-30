"""Direct PPO regularization of requested versus previously executed control."""
import torch


def control_continuity_loss(action, td, parameters):
    """Use the current policy mode; targets are detached pre-action actuator state.

    No neighboring trajectory reconstruction after minibatch shuffling is needed.
    Reset samples have no prior control. Urgent predicted conflicts and road
    recovery are excluded, so this term does not oppose emergency maneuvers.
    """
    info = td.get(("agents", "info"))
    previous = info.get("control_state").detach()
    valid = info.get("control_continuity_valid").bool().reshape(action.shape[:-1])
    if not bool(valid.any()):
        return action.sum() * 0.
    from utilities.constants import AGENTS
    normalizer = action.new_tensor([AGENTS["max_speed"],
                                   AGENTS["max_steering"] * torch.pi / 180])
    difference = (action - previous) / normalizer
    return difference.square().mean(-1)[valid].mean() * parameters.control_continuity_weight
