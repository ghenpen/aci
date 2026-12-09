"""Verify one self-supervised generator update on a real, unlabeled frame pair."""
import json

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image

from demo import ROOT, UPSTREAM, MotionMagModel, load_model, load_weights, to_tensor
from flow_models.raft.raft import RAFT
from flow_utils import normalize_flow, warp


def load_flow(state: dict[str, torch.Tensor], device: torch.device) -> tuple[RAFT, dict[str, torch.Tensor]]:
    flow = RAFT(OmegaConf.create({
        "small": False, "dropout": 0.0, "alternate_corr": False, "mixed_precision": False,
    }))
    prefix = "module.mm_loss_fn.flow_net.flowNet."
    frozen_state = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    flow.load_state_dict(frozen_state, strict=True)
    flow.eval().requires_grad_(False).to(device)
    return flow, frozen_state


def losses(generator: MotionMagModel, flow: RAFT, reference: torch.Tensor,
           current: torch.Tensor, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    pred = generator(torch.stack((reference, current), dim=2), alpha=alpha)[:, :, 0]
    with torch.no_grad():
        _, observed = flow(255 * reference, 255 * current, iters=5, test_mode=True)
    _, predicted = flow(255 * reference, 255 * pred, iters=5, test_mode=True)
    motion = F.l1_loss(predicted, alpha * observed)
    color = F.l1_loss(warp(pred, normalize_flow(predicted)), warp(current, normalize_flow(observed)))
    return motion, color


def main() -> None:
    device = torch.device("cuda")
    state = load_weights(ROOT / "weights" / "raft_chkpt_00140.pth")
    generator = load_model(state, device)
    flow, frozen_state = load_flow(state, device)

    frames = []
    for name in ("0001.png", "0020.png"):
        with Image.open(UPSTREAM / "data" / "example" / name) as image:
            x, y = image.width // 2, image.height // 2
            crop = image.convert("RGB").crop((x - 128, y - 128, x + 128, y + 128))
            frames.append(to_tensor(crop, device).unsqueeze(0))
    reference, current = frames
    alpha = 4.0
    optimizer = torch.optim.Adam(generator.parameters(), lr=1e-5)
    motion, color = losses(generator, flow, reference, current, alpha)

    probe = next(generator.parameters())
    motion_grad, = torch.autograd.grad(motion, probe, retain_graph=True)
    motion_norm = motion_grad.norm().item()
    if not 0 < motion_norm < float("inf"):
        raise RuntimeError(f"No usable gradient from motion loss to generator: {motion_norm}")
    before = probe.detach().clone()
    (motion + 10 * color).backward()
    torch.nn.utils.clip_grad_norm_(generator.parameters(), float("inf"), error_if_nonfinite=True)
    optimizer.step()

    delta = (probe.detach() - before).abs().max().item()
    frozen = all(torch.equal(value.cpu(), frozen_state[k]) for k, value in flow.state_dict().items())
    if not (delta > 0 and frozen):
        raise RuntimeError(f"Training check failed: generator delta={delta}, RAFT frozen={frozen}")
    report = {
        "alpha": alpha, "motion_loss": motion.item(), "color_loss": color.item(),
        "motion_grad_norm_first_weight": motion_norm, "max_update_first_weight": delta,
        "raft_unchanged": frozen,
    }
    output = ROOT / "outputs" / "train_step.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output, report)


if __name__ == "__main__":
    main()
