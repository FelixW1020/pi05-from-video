# Teaching pi0.5 from plain video

**pi0.5 normally learns only from robot demos where the arm's joints were recorded. Here it also learns from plain video: 35 videos on top of 10 demos took it from 9 to 46 successes in 100 tries.** In simulation.

A small inverse dynamics model (IDM) on top of V-JEPA 2 reads the joints and the actions out of the videos. pi0.5 then trains on them as if they were ordinary demos.

![A plain video, the joints read out of it, and all 100 tries of each version](docs/film.webp)

*[Full quality](docs/film.mp4). Every one of the 100 tries is shown, at real speed.*

## Result

**The task:** a two-armed robot picks up a cube with one arm and passes it to the other (ALOHA Transfer Cube). It counts only if the second arm ends up holding the cube alone, within 8 seconds. The cube starts in a new spot each time.

| pi0.5 trained on | successes in 100 tries | trained a second time |
|---|---|---|
| 10 demos | 9 | 4 |
| **10 demos + 35 plain videos** | **46** | **45** |
| 45 demos, joints recorded | 82 | not run |

All versions got the same 100 starting positions, which none had seen. The gain is 39 points (95 % interval 30 to 48). The test and its pass mark (at least 15 points) were written down before the first result, in the [NOTEBOOK](NOTEBOOK.md).

## How it works

1. **Teach the IDM on the 10 demos.** It sees V-JEPA 2's features of the video now and 0.3 s later, and learns which joint positions and actions belong to them.
2. **Let it read the 35 videos.** It is typically 1.6 degrees off per joint (nine in ten readings are within 6.2), and right about open or closed grippers in 96.6 % of frames.
3. **Train pi0.5 on all 45.** An ordinary LoRA fine-tune. pi0.5 itself is not changed, and the IDM is not needed when the robot runs.

```bash
./run.sh data aloha                                 # the demos
./run.sh targets aloha all                          # V-JEPA 2 features of every frame
python -m robots.label aloha                        # teach the IDM on 10 demos, label the 35 videos
./run.sh train aloha-label-few                      # pi0.5; aloha-lora-few is the 10-demo version
ROBOTS_NEW=1 ./run.sh eval aloha-label-few          # the final test
```

## Limits

- **The videos show the same robot, camera and task as the demos.** Videos of people, or of another robot, are a harder problem that this does not solve.
- **One task, in simulation.** It has not been tried on a real arm yet. On recordings of a real SO-101, the IDM reads the joints to about 2 degrees, after also learning poses from that arm's own old runs.
- **It does not have to be V-JEPA 2.** DINOv2, which sees single pictures, reads the joints equally well and the grippers slightly worse (94.0 %).
- **Predicting the future did not help.** The first idea was to have pi0.5 also predict what V-JEPA 2 sees a second later. With 10 demos that changed nothing: 12 against 11 of 100 here, 48 against 50 on Meta-World.

## Whose ideas

Labelling video with an IDM is known: [VPT](https://arxiv.org/abs/2206.11795) (OpenAI, 2022) did it for Minecraft, [DreamGen](https://arxiv.org/abs/2505.12705) (NVIDIA, 2025) for robots, on generated video. What is here is a measured test of it on pi0.5 with very few demos.

Predicting V-JEPA features beside a robot policy: [JEPA-WAM](https://arxiv.org/abs/2608.09381), [PLaW-VLA](https://arxiv.org/abs/2610.12285), [V-JEPA Policy](https://arxiv.org/abs/2609.37250), and TaraT's open-pi1, whose post started this project.

pi0.5 and openpi are by Physical Intelligence, V-JEPA 2 by Meta, ALOHA and its demos by Zhao et al.

## Licence

MIT, see [LICENSE](LICENSE). openpi, pi0.5 and V-JEPA 2 keep their own licences.
