# F.L.I.R.T: engagement engine

Camera → MediaPipe (faces + bodies) → engagement cues → **a verdict per person**, shown live on your laptop, in a web dashboard on your phone, and (next) on the glasses' OLED, left to right.

Levels: `WRAP IT UP` · `LOSING INTEREST` · `NEUTRAL` · `INTERESTED` · `ENGAGED`

## Run

```bat
cd "%USERPROFILE%\Desktop\F.L.I.R.T"
.venv\Scripts\activate
pip install -r requirements.txt
python flirt.py
```

The console prints the dashboard address:

```
  Dashboard:  http://192.168.1.23:5000   (same Wi-Fi on your phone)
```

Open it on your phone (same Wi-Fi) or at `http://localhost:5000` on the laptop. The first time, Windows Firewall asks about Python: allow **Private networks**.

No calibration is needed. Faces are scored as soon as they're seen.

| Option | What it does |
|---|---|
| `--no-window` | no OpenCV window; watch on the dashboard only |
| `--tiles 3` | also finds **small/far faces** (people further than ~2 m). Slower. |
| `--max-people 4` | how many faces to track |
| `--no-pose` | skip body tracking (faster) |
| `--source http://<esp32-ip>:81/stream` | use the ESP32-CAM instead of the webcam |
| `--udp <xiao-ip>:4210` | send verdicts to the XIAO + OLED |
| `--port 5000` | dashboard port |

Window keys: `q` quit · `d` debug text · `0`–`5` record label.

## The dashboard

- Live camera with every person's box, verdict and score bar
- **OLED preview**: exactly what the 128×64 OLED will show, people left → right
- Engagement-over-time graph (last 60 s, one line per person)
- A card per person: score, verdict, the reasons, a bar for every cue's influence, time spent in each level
- Record-label buttons and a **download CSV** link

## Multiple people

Every face gets an ID (P1, P2, …), and each person has their own cue history and score. IDs stay with a person while they move. Someone out of view for 2 s is dropped, and their number is reused. The lineup (bottom strip, OLED, dashboard) is always **left to right** as you see it.

## Speed of the score

The score **rises fast and falls slowly**. About one second of real smiling gets someone to ENGAGED in roughly 0.6 s, and the score stays at INTERESTED or above for about 5 s after they stop smiling. Any smile counts. Looking away drops the score in about 1 s. All timings are in `config.py` (`RISE_TAU`, `FALL_TAU`, …).

## Data and graphs

Every run logs every visible person 10×/s to `logs/session_<date>_<time>.csv`. To turn a log into graphs:

```bat
python analyze.py                 :: newest session
python analyze.py logs\session_20261208_231500.csv
```

This writes `logs/session_…_report/`:

| File | Contents |
|---|---|
| `score_timeline.png` | everyone's engagement over time with the level bands |
| `level_share.png` | % of time each person spent in each level |
| `cues_P<n>.png` | heatmap of which cues pushed each person's score up (green) or down (red) |
| `summary.csv` | per person: time in view, mean, peak, % engaged, % losing, main + / − cue |

## Training on your own face (optional)

Run `flirt.py` **alone in frame**. Press `1`–`5` (or tap the buttons on the dashboard) for the level you're acting, and `0` to stop. Do a few separate sessions, then:

```bat
python train.py
```

This prints a leave-one-session-out accuracy and writes `weights.json`, which is picked up automatically on the next run. Delete `weights.json` to go back to the defaults.

## OLED / XIAO packet

10× per second over UDP, people left → right:

```
<count>;<id>,<pct>,<level>;<id>,<pct>,<level>...
2;1,87,4;2,34,1          -> P1 87% ENGAGED | P2 34% LOSING
0;                       -> nobody in view
```

`level`: 0 WRAP IT UP · 1 LOSING · 2 NEUTRAL · 3 INTERESTED · 4 ENGAGED · −1 unknown (face just lost).

## Cues

| Cue | Meaning | Default weight |
|---|---|---|
| duchenne_smile | mouth smile **and** eyes squint (genuine) | +3.5 |
| social_smile | any other smile | +1.5 |
| eye_contact | where they actually look (head angle + eye angle) is at you | +2.0 |
| facing | head pointed at you | +1.0 |
| brow_raise / nod | eyebrow flash / nodding | +0.8 / +1.2 |
| lean_in | moving closer (+) or backing away (−) | +1.2 |
| look_away | share of the last 3 s spent not looking at you | −2.5 |
| look_down | gaze well below you (phone) | −1.5 |
| head_shake / lip_press / frown / yawn | (frown and lip press are ignored while smiling) | −1.5 / −1.0 / −1.5 / −2.5 |
| body_turned / arms_crossed | needs body pose | −1.5 / −0.5 |

**Laptop tip:** if you look at the screen instead of the camera, set `CAMERA_PITCH_OFFSET = -8` in `config.py`.

## Files

| File | What it does |
|---|---|
| `flirt.py` | main app: camera, overlay, logging, dashboard, UDP |
| `engine.py` | multi-person pipeline (tracking, tiles, per-person scoring) |
| `features.py` | MediaPipe output → cues |
| `scorer.py` | smoothing (fast up, slow down) + logistic score |
| `webserver.py`, `web/index.html` | dashboard (standard library, no extra install) |
| `outputs.py` | session CSV logger, OLED packet |
| `analyze.py` | graphs + summary from a log |
| `train.py` | fit `weights.json` to your own labelled data |
| `config.py` | every tunable number |
