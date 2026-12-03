# SigmaRL: A Sample-Efficient and Generalizable Multi-Agent Reinforcement Learning Framework for Motion Planning
<!-- icons from https://simpleicons.org/ -->

- [SigmaRL: A Sample-Efficient and Generalizable Multi-Agent Reinforcement Learning Framework for Motion Planning](#sigmarl-a-sample-efficient-and-generalizable-multi-agent-reinforcement-learning-framework-for-motion-planning)
  - [Welcome to SigmaRL!](#welcome-to-sigmarl)
  - [Install](#install)
  - [How to Use](#how-to-use)
    - [Training](#training)
    - [Testing](#testing)
  - [Project organization](#project-organization)
  - [Customize Your Own Maps](#customize-your-own-maps)
  - [News](#news)
  - [Publications](#publications)
    - [1. SigmaRL](#1-sigmarl)
    - [2. XP-MARL](#2-xp-marl)
  - [TODOs](#todos)
  - [Acknowledgements](#acknowledgements)

> [!NOTE]
> Check out our recent work [XP-MARL](#2-xp-marl)! It is an open-source framework that augments MARL with au<ins>x</ins>iliary <ins>p</ins>rioritization to address *non-stationarity* in cooperative MARL.

## Welcome to SigmaRL!
This repository provides the full code of **SigmaRL**, a <ins>S</ins>ample eff<ins>i</ins>ciency and <ins>g</ins>eneralization <ins>m</ins>ulti-<ins>a</ins>gent <ins>R</ins>einforcement <ins>L</ins>earning (MARL) for motion planning of Connected and Automated Vehicles (CAVs).

SigmaRL is a decentralized MARL framework designed for motion planning of CAVs. We use <a href="https://github.com/proroklab/VectorizedMultiAgentSimulator" target="_blank">VMAS</a>, a vectorized differentiable simulator designed for efficient MARL benchmarking, as our simulator und customize our own RL environment. The first scenario in [Fig. 1](#) mirrors the real-world coditions of our Cyber-Physical Mobility Lab (<a href="https://cpm.embedded.rwth-aachen.de/" target="_blank">CPM Lab</a>). Besides, we also support maps handcrafted in <a href="https://josm.openstreetmap.de/" target="_blank">JOSM</a>, an open-source editor for OpenStreetMap. [Below](#customize-your-own-maps) you will find detailed guidance to create your **OWN** maps.

<table>
  <tr>
    <td>
      <figure id="fig-scenario-cpm">
        <img src="https://github.com/cas-lab-munich/assets/blob/main/sigmarl/media/cpm_entire.gif?raw=true" width="360" height="320" />
        <figcaption>(a) CPM scenario.</figcaption>
      </figure>
    </td>
    <td>
      <figure id="fig-scenario-intersection">
        <img src="https://github.com/cas-lab-munich/assets/blob/main/sigmarl/media/intersection_2.gif?raw=true" height="320"/>
        <figcaption>(b) Intersection scenario.</figcaption>
      </figure>
    </td>
  </tr>
  <tr>
    <td>
      <figure id="fig-scenario-on-ramp">
        <img src="https://github.com/cas-lab-munich/assets/blob/main/sigmarl/media/on_ramp_1.gif?raw=true" width="360"/>
        <figcaption>(c) On-ramp scenario.</figcaption>
      </figure>
    </td>
    <td>
      <figure id="fig-scenario-roundabout">
        <img src="https://github.com/cas-lab-munich/assets/blob/main/sigmarl/media/roundabout_1.gif?raw=true" height="140"/>
        <figcaption>(d) "Roundabout" scenario.</figcaption>
      </figure>
    </td>
  </tr>
</table>

<p><strong>Fig. 1:</strong> Example scenarios (speed x2). All scenarios are listed in the variable <code>SCENARIOS</code> in <code>utilities/constants.py</code>.</p>



## Install
We use Python 3.9. Other versions may also work well. After git clone this repository, install the necessary packages using
```
pip install -r requirements.txt
```
We have tested that this repository works well in Windows and macOS.

## How to Use
### Training
Run `/main_training.py`; it now defaults to the current NOD-DGPPO configuration in
`configs/current/`. Pass `--config` explicitly for an ablation or archived
experiment. During training, all intermediate models that improve the saved
performance are retained.

To train from random initialization with geometric evidence and a learned error
scale, follow [the 250+70 iteration guide](docs/current/ERROR_SCALE_FROM_SCRATCH.md).
The separate [future-evidence/PPO-beta route](docs/current/NOD_FROM_SCRATCH.md)
also uses two stages. The default training profile and older `scratch_candidate`
profiles still depend on prior weights.

For the new candidate addressing false adjacent-lane avoidance and action
oscillation, see [footprint risk and continuous control](docs/current/FOOTPRINT_CONTROL.md).
It has independent 250+70 training configs and checkpoint directories.

For the task-only PPO experiments with the official SigmaRL 1.6.0 default
distance reward and a separate local-motion CBF reward, both with NOD/Safety disabled, see
[the reward comparison setup](docs/current/PPO_SIGMARL160_REWARD.md).

To add NOD and bounded Safety learning to the trained CBF PPO checkpoint, use
[the auxiliary training, Value refit, and control fine-tuning setup](docs/current/CBF_NOD_SAFETY.md).

The current branch first reproduces the original 4-vehicle task-only CBF PPO,
then loads its reward3.00 checkpoint for **30 auxiliary + 70 control iterations**.
It adds causal opinion/history-conditioned Safety Value while retaining the original
reward and reference-lane boundaries. Commands and outputs are in
[the training guide](docs/current/POLICY_ROLLOUT_SAFETY_FROM_SCRATCH.md).

`/scenarios/road_traffic.py` defines the RL environment, such as observation function and reward function. Besides, it provides an interactive interface, which also visualizes the environment. To open the interface, simply run this file. You can use `arrow keys` to control agents and use the `tab key` to switch between agents. Adjust the parameter `scenario_type` to choose a scenario. All available scenarios are listed in the variable `SCENARIOS` in `utilities/constants.py`. It is recommended to use the virtual visualization to check if the environment is as expected before training.
### Testing
After training, run `/main_testing.py` to test the current model, or pass
`--model-path` to select another checkpoint directory. See
[EXPERIMENTS.md](EXPERIMENTS.md) for active experiments and
[docs/README.md](docs/README.md) for the documentation index.

`main_testing.py` now defaults to the fixed error-scale NOD model with all vehicles
controlled by the Actor, deterministic actions and environment seed 101. Use
`--scenarios intersection_3 intersection_4 on_ramp_2_multilane roundabout_2` for
sequential visualization, or `--rule-fraction 0.5` to enable mixed rule control.
See [scenario visualization](docs/current/SCENARIO_VISUALIZATION.md) for video paths.

For the aerial-inspired roundabout with curved approaches, run
`python main_testing.py --scenario roundabout_realistic --no-speed-print`.
See [roundabout assets](docs/current/ROUNDABOUT_REALISTIC.md) for topology,
asset regeneration and output paths.

For the straight divided bottleneck (20 vehicles, 2-to-1-to-2 lanes per direction),
run `python main_testing.py --scenario bottleneck_1 --no-speed-print`.
See [bottleneck assets](docs/current/BOTTLENECK_SCENARIO.md) for geometry,
collision boundaries, editable assets and regeneration.

For the matched all-Actor comparison of NOD-DGPPO, SigmaRL, XP-MARL and TSC, run
`python utilities/evaluation_tase26.py`. The fixed three-model selection uses
the error-scale NOD control branch, retrained original SigmaRL, and released
ICRA25 XP-MARL M1. TSC uses `../sigmarl-traffic/outputs/TSC/seed5/` in its own
project and process. All methods share metrics and plotting in this project:
collision rate, throughput, trajectory jerk RMS, average speed, and smoothness.
The default six maps are CPM_entire, intersection_2, on_ramp_1, roundabout_1,
roundabout_realistic and bottleneck_1. New maps use identical native geometry,
entry spawning and physical-curb contacts across the four isolated runtimes.
Results go to `outputs/benchmarks/paper_metrics_with_tsc/seed5/mixed/four_methods/six_scenarios/`.
Use `--without-tsc` for the fixed three-model comparison. See
[the TSC evaluation guide](docs/current/TSC_BASELINE.md).
Train them inside this project with `python main_training.py --method sigmarl`
and `python main_training.py --method xp_marl`. Both use the official 1.2.0 root
`config.json` with noise off; XP-MARL differs only in the two priority settings.
New weights use `checkpoints/{method}_original/config_v1_2_0/`, preserving prior
training outputs. Then evaluate their new weights
with `python utilities/evaluation_tase26.py --baseline-checkpoints retrained`.
Use `--scenarios intersection_2` for just the intersection, or
`--baseline-checkpoints released` to explicitly select the historical published pair.
See [the original baseline guide](docs/current/ORIGINAL_BASELINES.md). The complete
protocol and output paths are documented in
[configs/benchmarks/README.md](configs/benchmarks/README.md).

## Project organization

The repository separates active work from historical experiments. Keep new
files in the corresponding directories instead of placing experiment configs,
outputs, or technical notes in the repository root.

```text
configs/
  baselines/     official SigmaRL and XP-MARL training profiles
  current/       selected NOD-DGPPO training configurations
  ablations/     matched ablation configurations
  benchmarks/    matched SigmaRL, XP-MARL, and NOD-DGPPO comparisons
  archive/       earlier DGPPO, NOD, and staged configurations

baselines/original_sigmarl/
  upstream/      untouched official 1.2.0 source, maps, and license
  worker.py      isolated original training/evaluation process

outputs/
  current/       selected model and current ablation results
  dependencies/  checkpoints required to reproduce the selected model
  benchmarks/    future cross-method benchmark results
  archive/       earlier training runs, diagnostics, videos, and comparisons

docs/
  current/       current method and rule-vehicle testing documentation
  reference/     reusable network, observation, and environment references
  archive/       historical implementation plans and experiment notes
  papers/        local reference papers
  data/          supporting spreadsheets
```

The repository root should normally contain only the main entry points,
`README.md`, `EXPERIMENTS.md`, and project metadata. Use the following rules
when adding work:

- Put the selected method configuration in `configs/current/`.
- Put controlled variants in `configs/ablations/` and SOTA comparison configs
  in `configs/benchmarks/`.
- Save benchmark results under `outputs/benchmarks/`; do not mix them with
  development runs.
- Move superseded configurations and results to their respective `archive/`
  directories without deleting checkpoints needed for reproducibility.
- Update [EXPERIMENTS.md](EXPERIMENTS.md) whenever the selected checkpoint,
  output path, or standard command changes.
- Update [docs/README.md](docs/README.md) whenever a document is added, moved,
  or changes status between current, reference, and archive.

Detailed configuration roles are listed in
[configs/README.md](configs/README.md). The current benchmark candidate and
common commands are listed in [EXPERIMENTS.md](EXPERIMENTS.md).

For the fixed paper-method specification, see
[Learning in NOD technical plan](docs/current/LEARNING_IN_NOD_TECHNICAL_PLAN.md).
The mainline separates supervised future risk-mitigation prediction from
PPO evidence assimilation: risk attention A is learned during candidate
supervision and frozen during control learning, while an independent beta
modulates the evidence term of the extended NOD equation. Actor/message
learning uses opinion-adjusted safety advantages. Architecture, losses, staged
sequence replay and gradient boundaries are specified together. Alternatives
and measured tradeoffs belong in the appendices rather than redefining the method.
The complete earlier evidence/scale, beta and PPO shared-A exploration is kept
in [Learning in NOD exploration record](docs/archive/LEARNING_IN_NOD_EXPLORATION_RECORD.md).
This documentation choice does not switch the repository's default checkpoint.

## Customize Your Own Maps
We support maps customized in <a href="https://josm.openstreetmap.de/" target="_blank">JOSM</a>, an open-source editor for ​OpenStreetMap. Follow these steps:
- Install and open JOSM, click the green download button
- Zoom in and find an empty area (as empty as possible)
- Select the area by drawing a rectangle
- Click "Download"
- Now you will see a new window. Make sure there is no element. Otherwise, redo the above steps.
- Customize lanes. Note that all lanes you draw are considered center lines. You do not need to draw left and right boundaries, since they will be determined automatically later by our script with a given width.
- Save the osm file and store it at `assets/maps`. Give it a name.
- Go to `utilities/constants.py` and create a new dictionary for it. You should at least give the value for the key `map_path`, `lane_width`, and `scale`.
- Go to `utilities/parse_osm.py`. Adjust the parameters `scenario_type` and run it.

## News
- [2024-09-15] Check out our recent work [XP-MARL](#2-xp-marl), an open-source framework that augments MARL with au<ins>x</ins>iliary <ins>p</ins>rioritization to address *non-stationarity* in cooperative MARL!
- [2024-08-14] We support customized maps in OpenStreetMap now (see [here](#customize-your-own-maps))!
- [2024-07-10] Our [CPM Scenario](#fig-scenario-cpm) is now available as an MARL benchmark scenario in VMAS (see <a href="https://github.com/proroklab/VectorizedMultiAgentSimulator/releases/tag/1.4.2" target="_blank">here</a>)!
- [2024-07-10] Our work [SigmaRL](#1-sigmarl) was accepted by the 27th IEEE International Conference on Intelligent Transportation Systems (IEEE ITSC 2024)!

## Publications
We would be grateful if you would refer to the papers below if you find this repository helpful.


### 1. SigmaRL
<div>
Jianye Xu, Pan Hu, and Bassam Alrifaee, "SigmaRL: A Sample-Efficient and Generalizable Multi-Agent Reinforcement Learning Framework for Motion Planning," <i>arXiv preprint arXiv:2408.07644</i>, 2024.

<a href="https://doi.org/10.48550/arXiv.2408.07644" target="_blank"><img src="https://img.shields.io/badge/-Preprint-b31b1b?logo=arXiv"></a> <a href="https://youtu.be/tzaVjol4nhA" target="_blank"><img src="https://img.shields.io/badge/-Video-FF0000?logo=YouTube"></a> <a href="https://github.com/cas-lab-munich/SigmaRL/tree/1.2.0" target="_blank"><img src="https://img.shields.io/badge/-GitHub-181717?logo=GitHub"></a>
</div>

- **BibTeX**
  ```bibtex
  @article{xu2024sigmarl,
    title={SigmaRL: A Sample-Efficient and Generalizable Multi-Agent Reinforcement Learning Framework for Motion Planning},
    author={Xu, Jianye and Hu, Pan and Alrifaee, Bassam},
    journal={arXiv preprint arXiv:2408.07644},
    year={2024},
  }
  ```

- **Reproduce Experimental Results in the Paper:**

  - Git checkout to the corresponding tag using `git checkout 1.2.0`
  - Go to [this page](https://github.com/cas-lab-munich/assets/blob/main/sigmarl/checkpoints.zip) and download the zip file `checkpoints.zip`. Unzip it, copy and paste the whole folder `checkpoints` to the **root** of this repository.
  - Run `utilities/evaluation_itsc24.py`.

  You can also run `/testing_mappo_cavs.py` to intuitively evaluate the trained models. Adjust the parameter `path` therein to specify which folder the target model was saved.
  *Note*: The evaluation results you get may slightly deviate from the paper since we carefully improved computation of the performance metrics.


### 2. XP-MARL
<div>
Jianye Xu, Omar Sobhy, and Bassam Alrifaee, "XP-MARL: Auxiliary Prioritization in Multi-Agent Reinforcement Learning to Address Non-Stationarity," <i>arXiv preprint arXiv:2409.11852</i>, 2024.

<a href="https://doi.org/10.48550/arXiv.2409.11852" target="_blank"><img src="https://img.shields.io/badge/-Preprint-b31b1b?logo=arXiv"></a> <a href="https://youtu.be/tzaVjol4nhA" target="_blank"><img src="https://img.shields.io/badge/-Video-FF0000?logo=YouTube"></a> <a href="https://github.com/cas-lab-munich/SigmaRL/tree/1.2.0" target="_blank"><img src="https://img.shields.io/badge/-GitHub-181717?logo=GitHub"></a>
</div>

- **BibTeX**
  ```bibtex
  @article{xu2024xpmarl,
    title={XP-MARL: Auxiliary Prioritization in Multi-Agent Reinforcement Learning to Address Non-Stationarity},
    author={Xu, Jianye and Sobhy, Omar and Alrifaee, Bassam},
    journal={arXiv preprint arXiv:2409.11852},
    year={2024},
  }
  ```

- **Reproduce Experimental Results in the Paper:**

  - Git checkout to the corresponding tag using `git checkout 1.2.0`
  - Go to [this page](https://github.com/cas-lab-munich/assets/blob/main/sigmarl/checkpoints.zip) and download the zip file `checkpoints.zip`. Unzip it, copy and paste the whole folder `checkpoints` to the **root** of this repository.
  - Run `utilities/evaluation_icra25.py`.

  You can also run `/testing_mappo_cavs.py` to intuitively evaluate the trained models. Adjust the parameter `path` therein to specify which folder the target model was saved.

## TODOs
- Effective observation design
  - [ ] Image-based representation of observations
  - [ ] Historic observations
  - [ ] Attention mechanism
- Improve safety
  - [ ] Integrating Control Barrier Functions (CBFs)
  - [ ] Integrating Model Predictive Control (MPC)
- Address non-stationarity
  - [x] Integrating prioritization (see the XP-MARL paper [here](#2-xp-marl))
- Misc
  - [x] OpenStreetMap support (see guidance [here](#customize-your-own-maps))
  - [x] Contribute our [CPM scenario](#fig-scenario-cpm) as an MARL benchmark scenario in VMAS (see news <a href="https://github.com/proroklab/VectorizedMultiAgentSimulator/releases/tag/1.4.2" target="_blank">here</a>)

## Acknowledgements
This research was supported by the Bundesministerium für Digitales und Verkehr (German Federal Ministry for Digital and Transport) within the project "Harmonizing Mobility" (grant number 19FS2035A).
