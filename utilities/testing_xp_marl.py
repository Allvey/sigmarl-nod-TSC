"""Dispatch XP-MARL visualization to its isolated original inference runtime."""
import json
from pathlib import Path

from baselines.original_sigmarl.runtime import launch_worker, validate_method
from utilities.constants import SCENARIOS


def visualize_xp_marl(args, metadata, checkpoint):
    metadata = Path(metadata).resolve()
    raw = json.loads(metadata.read_text())["parameters"]
    validate_method(raw, "xp_marl")
    if args.rule_fraction:
        raise ValueError("Original XP-MARL visualization currently requires --rule-fraction 0")
    output = metadata.parent / "visualization" / args.scenario / (
        f"xp_marl_envseed{args.env_seed}_{'final' if args.final_checkpoint else checkpoint}"
        + ("_stochastic" if args.stochastic_actions else ""))
    output.mkdir(parents=True, exist_ok=True)
    setup = dict(method="xp_marl", environment_backend="xpmarl_1_2_0",
                 model_path=str(metadata.parent), checkpoint="final" if args.final_checkpoint else checkpoint, scenario=args.scenario,
                 environment_seed=args.env_seed, n_agents=SCENARIOS[args.scenario]["n_agents"],
                 max_steps=args.max_steps, deterministic_actions=not args.stochastic_actions,
                 observation_noise=False, rule_fraction=0., rule_vehicles={})
    (output / "test_setup.json").write_text(json.dumps(setup, indent=2) + "\n")
    command = ["rollout", "--method", "xp_marl", "--metadata", str(metadata),
               "--scenario", args.scenario, "--num-agents", str(setup["n_agents"]),
               "--num-envs", "1", "--steps", str(args.max_steps), "--seed", str(args.env_seed),
               "--observation-noise", "off", "--output", str(output / "rollout.pth"),
               "--provenance-output", str(output / "evaluation_provenance.json"), "--render"]
    if not args.stochastic_actions:
        command.append("--deterministic")
    if args.final_checkpoint:
        command.append("--final-checkpoint")
    if not args.no_realtime:
        command.append("--realtime")
    if not args.no_video:
        command += ["--video-output", str(output / "video.mp4")]
    print("[XP-MARL] Original Actor + learned priorities + sequential action propagation", flush=True)
    print("[Test output] " + str(output), flush=True)
    launch_worker(command)
    return output
