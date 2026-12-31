# Teaching pi0.5 from plain video

**35 plain videos on top of 10 robot demos take pi0.5 from 9 to 46 successes in 100 tries** on a two-armed hand-over. The videos come without any arm data: a small network on V-JEPA 2 reads the joints out of the pictures, and pi0.5 trains on
what it read as if they were ordinary demos.

![A plain video, the arm read out of it, and all 100 tries](docs/film.gif)

| pi0.5 trained on | cube handed over, 100 new starting positions | trained a second time |
|---|---|---|
| 10 demos | 9 | 4 |
| **10 demos + 35 plain videos** | **46** | **45** |
| 45 demos with real arm data | 82 | not run |

Difference +39 points, 95 % interval +30 to +48. The test, the starting positions and the bar (+15) were written down before the first result ([NOTEBOOK.md](NOTEBOOK.md)). Simulation (ALOHA, gym-aloha).

## How it works

1. **Read.** V-JEPA 2 turns each moment of a video into 16 x 16 squares of features. A small network learns from the 10 demos which joint positions and commands belong to them. On the 35 videos it is 1.6 degrees
   off in the typical case (nine in ten readings within 6.2) and right about the grippers in 96.6 % of frames.
2. **Train.** pi0.5 gets an ordinary LoRA fine-tune on all 45, with real arm data for 10 and read arm data for 35. Nothing about pi0.5 changes, and nothing is added when it runs.

```bash
./run.sh data aloha                                 # the demos
./run.sh targets aloha all                          # V-JEPA 2 on every frame
python -m robots.label aloha                        # teach the reader on 10 demos, label the 35 videos
./run.sh train aloha-label-few                      # pi0.5; aloha-lora-few is the 10-demo baseline
ROBOTS_NEW=1 ./run.sh eval aloha-label-few          # the final test
```

## What did not work, and limits

- **Predicting the future did not help.** The first idea was to have pi0.5 also predict what V-JEPA 2 sees a second later. With 10 demos it made no difference: 12 against 11 of 100 on ALOHA, 48 against 50 on Meta-World.
- **Letting pi0.5 only watch the 35 videos** (that prediction, no labels) showed no sign of helping by half way and was stopped.
- **It does not have to be V-JEPA 2.** The same reader on DINOv2, which sees single pictures, reads the joints equally well and the grippers slightly worse (94.0 %).
- The videos show the same robot, camera and task as the demos. Videos of people, or of another robot, are a different and harder problem.
- One simulated task. Meta-World was left out because 10 demos there are already nearly as good as all of them.

## Whose ideas

Reading actions out of video with a model taught on a little labelled data is known: [VPT](https://arxiv.org/abs/2206.11795) (OpenAI, 2022) for Minecraft, [DreamGen](https://arxiv.org/abs/2505.12705) (NVIDIA, 2025) for robots.
Predicting V-JEPA features beside a robot policy: JEPA-WAM (2608.09381), PLaW-VLA (2610.12285), V-JEPA Policy (2609.37250), and TaraT's open-pi1, whose post started this project. What is here is the test on pi0.5
with very few demos. pi0.5 and openpi are by Physical Intelligence, V-JEPA 2 by Meta.
