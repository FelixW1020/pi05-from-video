# Notebook: pi0.5 that learns what comes next

## Goal
Teach pi0.5 to predict what V-JEPA 2 will see a moment later while it learns a task, and get a robot that needs fewer demos. One change against the ordinary fine-tune.
Deliverable: the training code, the result, and a video of the arm beside what the model expects to see.

## Not new, and whose it is
- JEPA-WAM (arXiv 2608.09381): V-JEPA prediction on pi0.5, during training only. The closest work.
- PLaW-VLA (2610.12285), V-JEPA Policy (2609.37250), VLA-JEPA (in LeRobot): relatives.
- open-pi1 (TaraT): a small robot model with V-JEPA 2 prediction, one-change test, 22.6 to 33.0 %. The post that started this project. Tip taken from it: each guess starts from its
  own piece of the picture.
- What I have not seen elsewhere in a quick search: the one-change test of pi0.5 with 10 demos, or on a real SO-101.

## Design (30 Dec 2026)
- pi0.5 cuts a picture into 16 x 16 squares and V-JEPA 2 (ViT-L, 256 px) has the same 16 x 16. A small head (3 M weights) reads pi0.5's last layer at each square and predicts V-JEPA 2's
  features of that square later on: 1 s for ALOHA, 0.4 s for Meta-World (its demos last about 1.3 s). The instruction is in the same layer, so the prediction may depend on it.
- Target: V-JEPA 2, frozen, on the 8 pictures up to the later moment, so movement is in it. Features are standardised per channel over the training frames.
- Loss: 1 - cosine, half the weight spread evenly, half on the squares that change. Its weight in the total is set by a rule fixed below, before any success rate is seen.
- When the robot runs, the head is gone: same model, same speed as pi0.5.
- Known roughness: openpi turns and crops training pictures a little (up to 5 degrees, 5 %), the targets are of the unturned picture. The shift stays under about one square.
- Same start, same order of training frames, same noise, same recipe (4,000 steps, batch 32, LoRA) as the baselines in pi05-robots. Test: with the loss weight at 0 the update is openpi's.

## Rules, written before any run
- **Weight:** measured on the trained parts of the picture and text layers, the prediction's gradient should be about as large as the action loss's, at the baseline's step 1000. One value for
  all datasets, rounded to one digit. Not tuned on success.
- **Baselines (already run, seed 0):** ALOHA cube hand-over with 10 demos 11 of 100; Meta-World five tasks with 10 demos each 52 of 100.
- **Pass:** at step 4,000, the same 100 starting positions, two training seeds each for both sides: mean over the two simulators at least +10 points, 95 % interval of the paired
  difference above 0, and neither simulator more than 5 points worse. Anything else is reported as not passed.
- **Control, if it passes:** `now`, the same loss predicting the present instead of the future. If that does as well, the future is not what helps, and the claim changes.
- Only after a pass: the desk demos, then the real arm on the 12 `fresh` layouts.

## Log
**30 Dec 23:43, loss weight fixed at 0.1.** Median gradient size on the picture encoder and the text part's LoRA, at the ordinary fine-tune's step 1000, after training only the head for 200 steps
(`robots/balance.py`): ALOHA action 0.0252, prediction 0.301, equal at weight 0.084; Meta-World 0.0318 and 0.218, equal at 0.15. Middle of the two (geometric), one digit: 0.1 for both.

**Mistakes on the way**
- The first test of "the prediction teaches pi0.5's own weights" failed because the tiny test model had no LoRA at all, so nothing was there to change. The test now has some, and also checks
  that frozen weights stay frozen.
- The balance measurement failed three times: frozen weights kept in 32 bits (GPU full), an underscore name not imported, and the model compiled into the program as a constant (28 GB of ordinary memory).
- Checked again because of a fault found in pi05-robots (black Meta-World pictures when several tasks are open in one program): the baseline's evaluator opens one task at a time. It is run
  once more with a guard that stops on a black picture.

**30 Dec 23:57, both first runs training** (`aloha-jepa-few` on an L40S, 1.61 s a step; `metaworld-jepa-few` on an A10G, 3.74 s a step). Action loss against the baseline's log: ALOHA 0.15866 and
0.12459 at steps 1 and 10, identical; Meta-World 0.0796 against 0.0797 (other GPU model). So the two sides differ in the prediction loss only. After 200 steps the head matches the squares that move
at 0.18 (cosine), about what "nothing changes" scores (0.20).
**Baseline run again with the picture guard:** Meta-World 0.32, 0.46 and 0.50 (first time 0.32, 0.46, 0.52). No black pictures; two episodes in 100 can flip between runs of the same weights.

**31 Dec 00:30, ALOHA at step 1,000: 2 of 50 against the baseline's 5 of 50** (touches 26 / 20, lifts 16 / 12). No sign of a large gain from predicting on the same ten demos.

**31 Dec 00:35, second version, written down before any 4,000-step result: `watch`.** The prediction needs no actions, so it can learn from demos that are only video. `aloha-watch-few`: the same ten demos with
arm data, and the other 35 training demos as pictures with the instruction only (no actions, no joint readings), prediction loss alone, 32 extra pictures a step, same weight 0.1, everything else as before.
Room to gain is large: 11 of 100 with ten demos, 73 with arm data for all 45.
- **Pass:** ALOHA, step 4,000, 100 starting positions, two training seeds: at least +15 points over the ordinary fine-tune on ten demos, 95 % interval above 0. `jepa` (ten demos, no video) is the control that
  shows whether the video or the loss itself did it.
- Related: VLA-JEPA pretrains on human video with V-JEPA targets. Here the video is of the same task and robot.

**31 Dec 00:52, ALOHA `jepa` at step 2,000: 0 of 50 against 5 of 50**, -10 points [-18, -2] on the same starting positions. It touches (29 / 26) and lifts (17 / 18) the cube as often, the second hand never
takes it. Recorded motion after the lift looks like the baseline's and the demos' (same distance to the nearest demo, no standing still), so it misses the grip rather than doing something else. The prediction
itself is learned well: 0.68 on squares that move, "nothing changes" scores 0.18. Learning to predict ten demos better does not make the robot better at the task.
`aloha-watch-few` runs since 00:27 on the third machine; the second Meta-World pair waits behind it.

**31 Dec 01:36, ALOHA `watch` at step 1,000: 4 of 50 against 5 of 50.** Lifts 20 against 12, touches 26 against 20, recorded error 0.374 against 0.393. Watching helps the arm find the cube a little, not finish.

**31 Dec 01:45, third version, written down before any 4,000-step result of `watch` and before its own first run: `label`.** Predicting the future never says which command made it happen. So the arm data is read
out of the video instead: a small network on V-JEPA 2 features learns joints and commands from the ten demos that have them, labels the other 35 videos, and pi0.5 gets the ordinary fine-tune on all 45. No
prediction loss, same recipe. Settings of the small network are chosen on the ten demos only (taught on seven, tested on three); the true arm data of the 35 is used once, to report the label error.
- **Pass:** as for `watch`: ALOHA, step 4,000, two training seeds, at least +15 points over ten demos alone, 95 % interval above 0.
- **Not new:** labelling video with an inverse dynamics model is VPT's idea (OpenAI, 2022), and DreamGen (NVIDIA) does it for robot policies. New at most: V-JEPA 2 as the reader for pi0.5, from ten demos.
- Three versions on one benchmark: with this many tries one can win by luck. Hence two seeds, and a last test on 100 starting positions no version has seen, for whichever is best.

**31 Dec 01:50, ALOHA `jepa` at step 4,000, seed 0: 12 of 100 against 11**, +1 point [-8, +10]; won 11, lost 10. Touches 62 / 51, lifts 40 / 32. The second seed is put off: with +1 here Meta-World would have to
gain 19 for the pass mark.
**Reader, taught on seven of the ten demos, tested on the other three:** joints off by 0.029 rad in the median (always the average pose: 0.136), 90 % under 0.148; gripper open or closed right in 96.8 %.
First try of its settings, nothing tuned.

**31 Dec 02:10, labels for the 35 videos.** Reader taught on all ten demos. Against the true arm data, used here for the first time: joints 0.028 rad in the median, 90 % under 0.109, commands the same;
grippers right in 96.6 %. Worst joints: the right wrist (0.06 to 0.08). `aloha-label-few` training since 02:10. *Lost time:* on the shared machine the reader filled the memory and swapped for 12 minutes.

**31 Dec 02:49, ALOHA `label` at step 1,000, seed 0: 16 of 50 against 5**, +22 points [+8, +36], won 13, lost 2. Touches 34 / 20, lifts 27 / 12. All 45 demos with true arm data gave 21 of 50 at this step.
**`watch` stopped at step 2,475 of 4,000:** 4 of 50 at step 1,000 and 2 of 50 at 2,000, against 5 and 5. It never reached the step its rule is about; it is counted as "no sign of help, not finished". Its GPU
does seed 1 of `label` and of the baseline.
**Real arm, prepared.** Of the 48 desk demos four are held out, 12 keep their arm data (three for each instruction, drawn with a fixed seed before looking), 32 are treated as video from the two cameras. The 8 corrections are
left out: they exist in three copies and would leak. The reader looks at every third frame; between them the joints are filled in evenly.

**31 Dec 03:14, the reader on the real arm is too coarse.** Taught on 12 desk demos, read on the 32 others: joints 4.3 degrees off in the median (shoulder, elbow, wrist 5 to 8), 90 % under 17.2, always the
average pose 24.0; gripper right in 94.4 %. In the middle of a demo the error doubles. A grasp on this arm needs one or two degrees. V-JEPA 2 saw 224 x 168 of the 640 x 480 pictures; next try: the
original video at 384 x 384. Settings are compared on the 12 demos only (eight to learn from, four to test).

**31 Dec 03:27, ALOHA `label`:** seed 0 at step 2,000 again 16 of 50 against 5 (+22 [+8, +36]). **Seed 1 at step 1,000: 6 of 50** (baseline seed 0: 5). Ten points between two seeds of the same recipe, so one run
proves little. The second seed of the baseline runs next. *Next lever:* better labels; the reader gets ALOHA's 480 x 640 pictures at 384 x 384 as well.

**31 Dec 04:23, ALOHA `label`, seed 0, step 4,000: 39 of 100 against 11**, +28 points [+17, +39], won 33, lost 5 (all 45 demos with true arm data: 73). Seed 1 at step 2,000: 14 of 50 against 5 (baseline seed 0).
**Version frozen here** (`label`, reader at 256 x 256, step 4,000) for the final test, before looking at it: 100 starting positions with simulator seeds 6,000 to 6,099, used by nothing so far, for `label` seeds 0
and 1, the 10-demo baseline seeds 0 and 1, and all 45 demos. The sharper reader on ALOHA is a separate question and will not be scored on these positions.
**No Meta-World for `label`:** 10 demos a task give 52 of 100 and all 43 give 59, so the rule's 15 points cannot be reached there. That is a limit of the claim: one simulated task so far, then the real arm.

**31 Dec 04:45, final test on 100 unseen starting positions, seed 0 of each:** 10 demos **9**, 10 demos + 35 videos with labels **46**, 45 demos **82**. Labels against 10 demos: +37 points [+26, +48], won 41,
lost 4. The cube is lifted in 71 of 100 instead of 34; most of what is still missing happens between lifting and the second hand (71 lifted, 46 handed over). Seed 1 of both follows.
**Meta-World `jepa`, seed 0, step 4,000: 48 of 100 against 50**, -2 points [-11, +7], won 9, lost 11. With ALOHA's +1 the mean over the two simulators is about 0: **`jepa` does not pass.** Predicting the
future did not help pi0.5 here with 10 demos, on either simulator. No second seed, no control: there is nothing to explain.

**04:47, `replay.py`:** the simulated arms set to the joints read from a video, frame by frame, beside that video. Demo 25, whose joint error (0.045 rad on average) is the median of the 35. Check of the playback
itself: with the true joints it differs from the recording by 0.31 of 255 a pixel. For the film.

**04:53, ALOHA `label`, seed 1, step 4,000: 35 of 100** (seed 0: 39; baseline seed 0: 11), +24 points [+14, +34] against that baseline, won 27, lost 3. The weak start of seed 1 (6 of 50 at step 1,000) was gone by
step 4,000. The preset rule compares with both baseline seeds; the second one is training. Its unseen positions are being scored now. `desk-lora-few` (12 desk demos, real arm) is training on `sim`.

**05:00, sharper pictures do not help the reader on the real arm:** 384 x 384 without cropping, taught on eight desk demos, read on four: 5.30 degrees in the median, 90 % under 24.0. At 256 it was 5.33 and 24.3.
**Why it fails:** the poses. In the four test demos the nearest pose the reader had been shown is 1 to 10 degrees away at first and **20 to 35 degrees away while the arm swings to the bin**, which is where the
error peaks. Eight or twelve demos do not cover the arm's poses. ALOHA's demos resemble each other more.
**Next, `arms.py`:** the arm's own earlier runs with ACT and FLUX (`eval_*`, same cameras, most of them failures) have the joints on record. The reader learns positions from them; the commands (as a step from the
position) only from the few demos. pi0.5 never trains on those runs. This changes the claim for the real arm: "12 demos, 32 plain videos, and a reader taught on the arm's own old attempts".
Some of those runs were on the 12 `fresh` test layouts. Only poses are learned from them, and nothing of them reaches pi0.5, but it is said here so that it can be weighed.

**05:03, final test on the 100 unseen positions, `label` seed 1: 45 of 100** (seed 0: 46; 10-demo baseline seed 0: 9), +36 points [+26, +47] against that baseline, won 39, lost 3. Baseline seed 1 follows around 06:40.

**05:50, does the reader need V-JEPA 2? No, not for the joints.** The same reader on DINOv2 (single pictures, same 16 x 16 squares), ALOHA, the same 35 videos:

| features | joints, median | 90 % under | gripper open or closed |
|---|---|---|---|
| V-JEPA 2 | 0.0278 rad | 0.109 | 96.6 % |
| DINOv2 | 0.0285 rad | 0.103 | 94.0 % |

No pi0.5 was trained on the DINOv2 labels, so whether the gripper difference matters for the success rate is open. The claim is about plain video, not about V-JEPA.

**05:50, the reader taught on the arm's old attempts** (10,672 more pictures), tested on four of the twelve demos: 90 % under 16.4 degrees instead of 26.1 with the same network without them; the swing 11 instead of 18
to 23. The median stays at 5.7 (7.5 without). On the 32 videos: 4.85 median, 90 % under 15.2. Even at the start of a demo, always the same pose, it is 5 degrees off, so the network is imprecise in itself. Next: a
reader that locates points on the arm (averaged place over squares) instead of attention with learned questions. Compared on the same four demos.

**06:09, the reader for the real arm works.** `Spots` in `arms.py` finds 48 points in each picture and works out the joints from where they are. On four of the twelve demos, never shown to it:

| reader | joints, median | 90 % under | gripper right |
|---|---|---|---|
| attention, demos only | 7.5 degrees | 26.1 | 89.3 % |
| attention, + the arm's old attempts | 5.7 | 16.4 | 95.2 % |
| points, demos only | 4.0 | 24.8 | 88.3 % |
| **points, + the arm's old attempts** | **2.2** | **9.1** | **96.8 %** |

Settings were chosen on those four. On the 32 videos (taught on all twelve): **1.9 degrees in the median, 90 % under 9.9, gripper right in 96.5 %**. Three videos (2, 5, 14, all orange into the left bin) are read about
10 degrees wrong on average. Could the reader know? Rule set before looking: leave out videos where its three networks disagree more than twice the usual amount. They disagree about equally everywhere, so none is
left out and the three wrong ones stay in.
`desk-label-few` (12 demos + 32 videos) starts on `train` after the baseline's second seed; `desk-lora-few` (12 demos) is training on `sim`. On two cameras a run takes about 3 h 20 min.

**06:18, a second version for ALOHA, `points`:** the same as `label` with the point-finding reader found on the real arm. Rules before any result: it is trained only if that reader is clearly better on three of
the ten demos; its own final test is on another 100 unseen starting positions (seeds 7,000 to 7,099), `label` and the 10-demo baseline beside it. Whatever comes out, the result of `label` stands as reported.

**06:31, the point-finding reader on ALOHA, demos only:** on three held-back demos 0.0276 rad in the median, 90 % under 0.157 (`label`'s reader: 0.0293 and 0.150). Better in the middle, not in the tail: **not clearly
better, so not trained on.** On its own demos it is now almost exact, so what is missing are poses, as on the real arm.
**Next, `tries.py`:** the robot's own earlier tries as extra poses, as on the real arm: the 100 filmed tries of the 10-demo policy (91 failures, start positions 6,000 to 6,099, joints on record every fifth step).
Commands are still learned from the ten demos alone. Same rule as before for using it: clearly better on the three held-back demos. The policy that made the tries was trained on all ten demos, so those three are a
slightly easy test; the 35 videos are the fair one, read once at the end.
`desk-label-few` started at 06:33.

**31 Dec 06:37, `label` PASSES the final test** (100 unseen starting positions, two training seeds a side): 10 demos 9 and 4, with the 35 videos 46 and 45. Mean difference **+39 points [+30, +48]** (starting
positions resampled, seeds averaged). The bar was +15 with the interval above 0. All 45 demos with true arm data: 82 (one seed).

**06:41, the reader with the robot's own tries (ALOHA), three held-back demos:** 0.0252 rad in the median, 90 % under 0.130, gripper right in 97.7 %, against 0.0293, 0.150 and 96.8 % for `label`'s reader. A gain, not a clear
one: the largest errors stay at the right wrist's roll (0.09 to 0.12), which the camera from above hardly shows. **Not trained on, by the rule above.** The version `points` ends here; seeds 7,000 to 7,099 stay unused.

**08:25, the baseline's second seed on the original starting positions** (10 demos, `aloha-lora-few-s1`): 14 % of 50 at step 1000, 6 % of 50 at step 2000, 5 of 100 at the end. The first seed ended at 11, `label` at 39 and 35. More training does
not help it: ten demos are too few.
**08:22, `desk-lora-few` is finished** (3 h 32 min). `desk-label-few` is halfway, done about 10:00.

**31 Dec 19:55, the film drawn again, sharper** (`tools/film.py`, for the post). The dataset's videos are 640 x 480, so the demo of the film is played again in the simulator from its recorded commands (`tools/film_replay.py`) and drawn at 2880 x 2160 (`tools/film_hero.py`).
It is the same demo: the cube starts where the first frame shows it, every frame differs from the recording by 0.42 of 255 on average, the cube is 1.1 pixels away on average (2.4 at most), and the hand-over succeeds. The lines on the arms are the joints
read from the original 640 x 480 recording, not from the new drawing. The 100 tries are the same clips as before (9 and 46, same starting positions).
