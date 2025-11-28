#!/usr/bin/env python3

import serial.tools.list_ports
import serial
import time
import re
import numpy as np
import csv
import os
from collections import deque
from sklearn.ensemble import RandomForestClassifier
import joblib

# ============================================================
# 1) GSR RANGES (YOUR EXACT VALUES)
# ============================================================
GSR_WET_MIN = 500
GSR_WET_MAX = 900
GSR_DRY_MIN = 800
GSR_DRY_MAX = 1200
GSR_NO_CONTACT_MIN = 1900

# ============================================================
# 2) SPIKE DETECTION (UPDATED FOR YOUR ARRAY)
# ============================================================
HR_WINDOW = 8
HR_SPIKE_ABS = 40       # detects 100→180 and 90→150, ignores 70→100
HR_SPIKE_REL = 0.20     # relative threshold

# ============================================================
# 3) FLAGS TO SEND BACK TO ESP32
# ============================================================
FLAG_PANIC = b'1\n'
FLAG_NONPANIC = b'2\n'

# ============================================================
# 4) PATH FOR TRAINED MODEL
# ============================================================
MODEL_PATH = "model.joblib"

# ============================================================
# 5) CSV LOGGING
# ============================================================
LOG_CSV = "gsr_hr_log.csv"


# ============================================================
# 6) PARSING OF YOUR ACTUAL SERIAL FORMAT
# ============================================================
def parse_numbers(s):
    nums = re.findall(r"[-+]?\d*\.\d+|\d+", s)
    vals = []
    for n in nums:
        try:
            vals.append(float(n))
        except:
            vals.append(None)
    return vals

def parse_hr_line(line):
    nums = parse_numbers(line)
    for n in nums:
        if n is None:
            continue
        if 30 <= n <= 220:
            return int(n)
    return None

def parse_gsr_line(line):
    if "inf" in line.lower():
        return 0

    nums = parse_numbers(line)
    for n in nums:
        if n is None:
            continue
        if 0 <= n <= 4095:   # ADC range
            return int(n)

    return None


# ============================================================
# 7) CLASSIFY GSR
# ============================================================
def classify_gsr(adc):
    if adc is None:
        return "unknown"
    if adc == 0:
        return "no_contact"
    if adc >= GSR_NO_CONTACT_MIN:
        return "no_contact"
    if GSR_WET_MIN <= adc <= GSR_WET_MAX:
        return "wet"
    if GSR_DRY_MIN <= adc <= GSR_DRY_MAX:
        return "dry"
    return "unknown"


# ============================================================
# 8) UPDATED SPIKE DETECTOR (matches your example)
# ============================================================
def hr_spike_detect(hr_history, new_hr, abs_thresh=HR_SPIKE_ABS, rel_thresh=HR_SPIKE_REL):
    if new_hr is None:
        return False

    # check jump vs last reading
    if len(hr_history) >= 1:
        last = hr_history[-1]
        if (new_hr - last) >= abs_thresh:
            return True

    # check jump vs baseline median
    if len(hr_history) >= 3:
        baseline = float(np.median(list(hr_history)))
        abs_diff = new_hr - baseline
        rel = abs_diff / (baseline + 1e-9)
        if abs_diff >= abs_thresh and rel >= rel_thresh:
            return True

    return False


# ============================================================
# 9) AUTO-MODEL TRAINING (synthetic but matches the rule)
# ============================================================
def train_synthetic_model(path=MODEL_PATH):
    import random
    data = []

    for _ in range(2500):
        state = random.choice(["wet","dry","none"])

        if state == "wet":
            gsr = int(np.clip(np.random.normal(700, 80), 0, 4095))
        elif state == "dry":
            gsr = int(np.clip(np.random.normal(1000, 120), 0, 4095))
        else:
            gsr = int(np.clip(np.random.normal(2100, 150), 0, 4095))

        hr_base = random.randint(60, 90)

        if state == "wet" and random.random() < 0.18:
            hr = hr_base + HR_SPIKE_ABS + random.randint(5,25)
        else:
            hr = hr_base + random.randint(-3,3)

        hr_delta = hr - hr_base
        spike = hr_delta >= HR_SPIKE_ABS

        label = 1 if (classify_gsr(gsr) == "wet" and spike) else 0

        data.append([gsr, hr, hr_base, hr_delta, label])

    import pandas as pd
    df = pd.DataFrame(data, columns=["gsr","hr","hr_base","hr_delta","label"])
    X = df[["gsr","hr","hr_base","hr_delta"]].values
    y = df["label"].values

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X, y)
    joblib.dump(clf, path)
    print("Model saved to", path)
    return clf


def load_or_make_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    print("Training synthetic model...")
    return train_synthetic_model()


# ============================================================
# 10) CSV LOG HEADER
# ============================================================
def ensure_csv_header():
    if not os.path.exists(LOG_CSV):
        with open(LOG_CSV, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ts","gsr","state","hr","baseline","delta","spike","model_pred","panic"])


# ============================================================
# 11) MAIN SERIAL LOOP (your COM logic kept)
# ============================================================
def main():
    ports = serial.tools.list_ports.comports()
    portsList = []

    for p in ports:
        portsList.append(str(p))
        print(str(p))

    val = input("Select Port: COM")
    portVar = None

    for x in portsList:
        if x.startswith("COM" + str(val)):
            portVar = "COM" + str(val)

    if portVar is None:
        print("Invalid port")
        return

    ser = serial.Serial()
    ser.port = portVar
    ser.baudrate = 9600
    ser.open()

    print("Listening on", portVar)

    model = load_or_make_model()
    ensure_csv_header()

    hr_hist = deque(maxlen=HR_WINDOW)
    pending_hr = None
    pending_gsr = None

    try:
        while True:
            if ser.in_waiting:
                raw = ser.readline().decode("utf-8", errors="ignore").strip()

                # detect HR
                if "Heart rate" in raw:
                    pending_hr = parse_hr_line(raw)

                # detect GSR
                if "Gsr" in raw:
                    pending_gsr = parse_gsr_line(raw)

                # evaluate only when BOTH HR + GSR seen
                if pending_hr is not None and pending_gsr is not None:

                    hr = pending_hr
                    gsr = pending_gsr

                    baseline = float(np.median(list(hr_hist))) if len(hr_hist) > 0 else None
                    hr_delta = (hr - baseline) if baseline is not None else 0

                    spike = hr_spike_detect(hr_hist, hr)
                    state = classify_gsr(gsr)

                    # ML features
                    feat = [[gsr, hr, baseline if baseline else 0, hr_delta]]
                    pred = int(model.predict(feat)[0])
                    panic = bool(pred)

                    ts = time.strftime("%Y-%m-%d %H:%M:%S")
                    print(f"[{ts}] GSR={gsr}({state}) HR={hr} base={baseline} delta={hr_delta} spike={spike} PANIC={panic}")

                    # log
                    with open(LOG_CSV, "a", newline="") as f:
                        w = csv.writer(f)
                        w.writerow([ts, gsr, state, hr, baseline, hr_delta, int(spike), pred, int(panic)])

                    # send back flag
                    if panic:
                        ser.write(FLAG_PANIC)
                        print(">>> PANIC SENT. EXITING.")
                        ser.close()
                        break
                    else:
                        ser.write(FLAG_NONPANIC)

                    # update HR history & reset pending vals
                    hr_hist.append(hr)
                    pending_hr = None
                    pending_gsr = None

    except KeyboardInterrupt:
        ser.close()
        print("Stopped.")


if __name__ == "__main__":
    main()
