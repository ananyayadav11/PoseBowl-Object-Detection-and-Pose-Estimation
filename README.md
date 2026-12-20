# Spacecraft Detection and Pose Estimation


Give this pipeline a camera image of a satellite and it draws a box around it, estimates how it is turned, and estimates how far away it is. It's a software project, run entirely in simulation, and it is inspired by NASA's Pose Bowl challenge (run by DrivenData).

![Pipeline output on held-out synthetic images](figures/demo_grid.png)

*Held-out test images picked at the 10th, 30th, 50th, 70th and 90th percentile of orientation error, plus the worst case. Yellow is the detector box, white axes are the true orientation, colored axes are the prediction. The worst case is a missed detection: the box landed in the corner of the frame, nowhere near the satellite.*

## Why I built this

Checking a damaged satellite with astronauts, robotic arms or LIDAR is dangerous and expensive. A small inspector spacecraft with a single camera could do it cheaply, but only if it can find the target and work out its pose on its own, using very little onboard computing. That is the problem Pose Bowl was about, and I wanted to see how far I could get with a free Colab GPU and honest evaluation.

## How it works

1. **Detect.** A YOLOv8s model finds the satellite and gives a box.
2. **Crop.** I cut a window around the box, sized so it covers about 2 m of the satellite, and resize it to 128x128.
3. **Orientation.** A ResNet50 looks at the crop and predicts a unit quaternion. The loss is the chord distance between the predicted and true quaternion, after flipping the sign of the prediction toward the truth, because `q` and `-q` are the same rotation. The reported error is the angle between prediction and truth: `theta = 2 * arccos(|q_true . q_pred|)`.

4. **Position.** No learning here, just pinhole geometry. Let `m` be the box's longer side in pixels, `fx` about 3003 px, `c2` about 1.16 m (a fitted size constant), and `(u, v)` the box center. Then:
   - `z = c2 * fx / m`
   - `x = (u - 960) * z / fx`
   - `y = (v - 600) * z / fx`

   I fitted `c2` on 400 training images only.
## Results

Everything below is from the 2,400 synthetic test images of one satellite (Tango), split by image, unless noted. The orientation and position rows cover the 2,367 of those where the detector returned a box. The test set was never used for training or for choosing checkpoints, though I did look at it several times while deciding what to try next.

| What | Result | Compared with |
| --- | --- | --- |
| Detector on Pose Bowl validation (3,701 images) | mAP@0.5 = 0.950, mAP@0.5:0.95 = 0.809, precision 0.941, recall 0.900 | n/a |
| Detector on Tango, never trained on it | box returned on 98.6% of test images (2,367 of 2,400) | n/a |
| Orientation, full pipeline | median 7.3°, mean 16.8°, 67% under 10° | guessing a random orientation: about 134° |
| Orientation, crop from ground truth (best case) | median 6.0°, mean 8.6° | n/a |
| Position | median 0.78 m, mean 2.95 m, 95th percentile 6.0 m | always guessing the mean position: 4.31 m |
| Distance | median error 8.6% | n/a |
| CPU time, Colab, no GPU | about 0.81 s detection + 0.44 s orientation | the competition allowed about 1 s and 5 s, but on different hardware |

A few things worth knowing about these numbers:

- The mean orientation error is more than double the median because about 5.5% of images (131 of 2,367) fail badly, with errors above 90°. For 90 of those 131, the detector's box clearly missed the satellite, so most of the tail is a detection problem and not an orientation problem. I haven't explained the other 41.
- The full-pipeline median started at 25° when I first fed the model detector crops. The box centers sat about 9% of the window away from where I had trained, so the model was seeing inputs it had never seen. Training on the detector's own crops brought it to 7.3°. It also had extra training along the way, so I wouldn't credit that one change alone.
- Training isn't perfectly repeatable on a GPU. An earlier run of a similar recipe gave a median of 13° and another gave 20°, so read single numbers with a few degrees of slack.

## Real images

SPEED has only 5 real images with labels. The detector found the satellite in all 5, but the orientation error was much worse (median 32°). With 5 images that isn't a metric. It only shows there is a sim-to-real gap, since the model has only seen synthetic renders.

## What didn't work

This is probably the part I learned the most from, so I kept it.

- **My first pose results were all around 130° off.** I spent a while debugging models, and then I measured the pairs I had built: the median true rotation between them was 131°. A random rotation has a median angle of about 132°, so the models were at chance and the error just equalled the size of the rotation. The pairs were the problem.
- **SIFT with RANSAC** never beat predicting no rotation at all (about 9.4° on close pairs), even after I fixed the essential-matrix twin-solution choice and masked out the Earth background.
- **A Siamese pair network** memorized its training pairs. Training loss fell while validation stayed at the no-rotation baseline.
- **Composing two single-image orientation predictions** into a relative rotation gave 15.9°, worse than the 9.4° of predicting no rotation. Two errors of roughly 13° each don't cancel.

That matches what the competition found: only 8 teams beat the stationary baseline on the pose track. I did not solve relative pose.

## Limitations

- One satellite, one synthetic renderer. Orientation is defined relative to Tango's own body axes, and the distance constant is Tango's apparent size, so neither carries over to another spacecraft. Only the detector is generic.
- The real-image check is 5 images.
- The camera matrix comes from constants in the UrsoNet code, not from the dataset.
- No uncertainty estimate and no fallback: it always returns an answer, even when the box is wrong.
- CPU timing is a sum of two separate measurements on Colab, not a run on flight-like hardware, and I didn't measure memory.
- This is not a Pose Bowl leaderboard result. The data, task and metric differ.

## Repo layout

- `notebooks/01_detection.ipynb`: the YOLOv8 detector (Track 1)
- `notebooks/02_pose_experiments.ipynb`: SIFT, the pair network, the in-plane test and the first orientation model, kept because the negative results above come from here
- `notebooks/03_final_pipeline.ipynb`: the final orientation model, detector crops, translation, timing and the demo figure
- `figures/`: the demo grid
- `docs/`: the full project document, with every number explained

## Reproducing it

The notebooks were written in Google Colab with a free T4 GPU. If you run the final one, a few things will save you time:

1. Download the data (links below). SPEED is about 10 GB.
2. Load the detector **before** building the TensorFlow model in the same session. TensorFlow grabs most of the GPU memory, and YOLO then runs out of memory.
3. Don't rerun the cells in `02_pose_experiments` that make a new train/test split. The weights are only valid for the split they were trained on, so I saved the splits as `.npy` files.
4. Weights are too big for GitHub: the orientation model is about 485 MB and is hosted here: **[LINK]**. The YOLO checkpoint is about 22 MB: **[LINK]**.

## Data and credits

- Detection images: the Kaggle mirror of the Pose Bowl data, `aparajuli/posebowl`.
- Pose images: SPEED, `mkisantal/satellite-pose-estimation-dataset`.
- Pose Bowl challenge by DrivenData for NASA, and the winners' write-up on the DrivenData blog, which shaped how I approached this.
- Camera constants from the UrsoNet code for SPEED.

## What I would do next

- Add a detector confidence check with a fallback, since that would remove most of the large errors.
- Put a small Gradio demo on Hugging Face Spaces, where you upload a SPEED-style image and get back the detector box, the predicted axes and the estimated distance. It would only handle Tango-like synthetic frames: the detector is generic, but orientation and distance are specific to this one satellite.
