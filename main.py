#!/usr/bin/env python3
"""
Resistance-based panic detector (use with ESP32 output lines like):
  Heart rate: 100
  Human resistance: 36.32 kΩ

Rules:
  - Resistance < 15 kΩ   -> no_contact
  - 15 <= resistance <= 35 -> dry
  - resistance > 35 kΩ   -> wet

Panic = (runtime spike detected: upward >= 40 bpm) AND (resistance state == 'wet')
Additionally requires model agreement (model trained on synthetic sequences).
"""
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

# ---------------- CONFIG ----------------
HR_WINDOW = 8
HR_SPIKE_ABS = 40
HR_SPIKE_REL = 0.20

FLAG_PANIC = b'1\n'
FLAG_NONPANIC = b'2\n'

MODEL_PATH = "model_resistance.joblib"
LOG_CSV = "resistance_hr_log.csv"

HR_PAIR_TIMEOUT = 6.0  # seconds: max age of HR to be paired with next resistance reading

# ---------------- parsing helpers ----------------
num_re = re.compile(r"[-+]?\d*\.\d+|\d+")

def parse_numbers(s):
    return [float(n) for n in num_re.findall(s)] if s else []

def parse_hr_line(line):
    # Strict: accept only lines starting with "Heart rate"
    if not line or not re.match(r"^\s*Heart\s*rate", line, re.IGNORECASE):
        return None
    nums = parse_numbers(line)
    for n in nums:
        if 30 <= n <= 220:
            return int(round(n))
    return None

def parse_resistance_line(line):
    """
    Parse lines like:
      "Human resistance: 36.32 kΩ"
    Returns resistance in kΩ as float, or None.
    """
    if not line or not re.search(r"human\s*resist", line, re.IGNORECASE):
        return None
    # Some lines may include 'inf' or other; treat 'inf' as very large -> no contact? but we use numeric parsing
    if "inf" in line.lower():
        return None
    nums = parse_numbers(line)
    if not nums:
        return None
    # choose the first numeric token (usually the resistance)
    # if value is in ohms range (large), assume it's in kohm already in prints (they show kΩ)
    val = float(nums[0])
    return float(val)  # already in kΩ per your ESP prints

# ---------------- resistance classification ----------------
def classify_resistance(kohm):
    """
    - <15 -> no_contact
    - 15 <= x <= 35 -> dry
    - >35 -> wet
    """
    if kohm is None:
        return "unknown"
    try:
        v = float(kohm)
    except:
        return "unknown"
    if v < 15.0:
        return "no_contact"
    if 15.0 <= v <= 35.0:
        return "dry"
    if v > 35.0:
        return "wet"
    return "unknown"

# ---------------- HR spike detector (strict upward spike) ----------------
def hr_spike_detect(hr_history, new_hr, abs_thresh=HR_SPIKE_ABS, rel_thresh=HR_SPIKE_REL):
    if new_hr is None:
        return False
    # primary: jump vs last sample
    if len(hr_history) >= 1:
        last = hr_history[-1]
        if (new_hr - last) >= abs_thresh:
            return True
    # secondary: vs baseline median
    if len(hr_history) >= 3:
        baseline = float(np.median(list(hr_history)))
        abs_diff = new_hr - baseline
        rel = abs_diff / (baseline + 1e-9)
        if abs_diff >= abs_thresh and rel >= rel_thresh and new_hr > baseline:
            return True
    return False

# ---------------- synthetic model training (resistance-aware) ----------------
def train_synthetic_model(path=MODEL_PATH):
    """
    Synthesizes time-series sequences using resistance (kΩ) instead of ADC,
    injects strict upward spikes relative to previous HR, and labels panic only
    when resistance state == 'wet' AND upward spike occurs.
    """
    import random, pandas as pd
    from sklearn.ensemble import RandomForestClassifier

    rows = []
    num_sequences = 800
    for _ in range(num_sequences):
        # pick a resistance state for the sequence
        state = random.choices(["wet", "dry", "no_contact"], weights=[0.35, 0.50, 0.15])[0]
        L = random.randint(30, 80)
        # baseline HR for sequence
        hr_base = random.randint(60, 85)
        hr_history = [hr_base] * 5
        will_spike = (state == "wet") and (random.random() < 0.18)
        spike_pos = random.randint(6, L-3) if will_spike else -1

        for t in range(L):
            # resistance (kΩ) generation per state
            if state == "wet":
                resist = float(np.clip(random.gauss(50.0, 8.0), 36.0, 120.0))  # >35 typical
            elif state == "dry":
                resist = float(np.clip(random.gauss(25.0, 4.0), 15.0, 35.0))
            else:  # no_contact
                resist = float(np.clip(random.gauss(8.0, 3.0), 0.1, 14.9))

            last_hr = hr_history[-1]
            if t == spike_pos:
                hr = last_hr + HR_SPIKE_ABS + random.randint(3, 30)
            else:
                hr = int(max(30, min(200, random.gauss(hr_base, 3))))

            spike_now = (hr - last_hr) >= HR_SPIKE_ABS
            state_label = classify_resistance(resist)
            label = 1 if (state_label == "wet" and spike_now) else 0

            hr_baseline = int(np.median(hr_history))
            hr_delta = hr - hr_baseline

            rows.append([resist, hr, hr_baseline, hr_delta, label])

            hr_history.append(hr)
            if len(hr_history) > 20:
                hr_history.pop(0)

    df = pd.DataFrame(rows, columns=["res_kohm", "hr", "hr_base", "hr_delta", "label"])
    X = df[["res_kohm", "hr", "hr_base", "hr_delta"]].values
    y = df["label"].values

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X, y)
    joblib.dump(clf, path)
    print("Model saved to", path)
    return clf

def load_or_make_model():
    if os.path.exists(MODEL_PATH):
        try:
            m = joblib.load(MODEL_PATH)
            print("Loaded model:", MODEL_PATH)
            return m
        except Exception as e:
            print("Failed to load model:", e)
    print("Training synthetic model (quick)...")
    return train_synthetic_model()

# ---------------- CSV logging (UTF-8) ----------------
def ensure_csv_header():
    if not os.path.exists(LOG_CSV):
        with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ts","res_kohm","state","hr","baseline","delta","spike","model_pred","panic","raw_res_line","raw_hr_line"])

def append_log_row(row):
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(row)

# ---------------- MAIN: strict filtering + pairing ----------------
def main():
    ports = serial.tools.list_ports.comports()
    for p in ports:
        print(str(p))
    val = input("Select Port: COM")
    portVar = None
    for p in ports:
        if str(p).startswith("COM" + str(val)):
            portVar = "COM" + str(val)
    if portVar is None:
        print("Port not found")
        return

    ser = serial.Serial()
    ser.port = portVar
    ser.baudrate = 115200
    ser.timeout = 1.0
    try:
        ser.open()
    except Exception as e:
        print("Failed to open serial:", e)
        return

    # drain brief startup noise
    t0 = time.time()
    while time.time() - t0 < 1.0:
        if ser.in_waiting:
            _ = ser.readline()

    model = load_or_make_model()
    ensure_csv_header()

    # hr_queue holds tuples (hr_value, timestamp, raw_line)
    hr_queue = deque()
    hr_hist = deque(maxlen=HR_WINDOW)

    print("Listening (filtered) on", portVar)

    try:
        while True:
            if ser.in_waiting:
                raw_bytes = ser.readline()
                if not raw_bytes:
                    continue
                raw = raw_bytes.decode('utf-8', errors='replace').strip()

                # Try parse HR strictly
                hr_val = parse_hr_line(raw)
                if hr_val is not None:
                    hr_queue.append((hr_val, time.time(), raw))
                    print(f"[DBG] Queued HR={hr_val} (queue_len={len(hr_queue)})")
                    continue

                # Try parse Resistance strictly (look for "Human resistance")
                res_val = parse_resistance_line(raw)
                if res_val is not None:
                    # purge stale HRs
                    now = time.time()
                    while hr_queue and (now - hr_queue[0][1]) > HR_PAIR_TIMEOUT:
                        dropped = hr_queue.popleft()
                        print(f"[DBG] Dropped stale HR={dropped[0]} (age={now - dropped[1]:.1f}s)")

                    if hr_queue:
                        paired_hr, ts_hr, paired_hr_raw = hr_queue.popleft()
                    else:
                        print("[DBG] Resistance received but no recent HR queued -> ignoring")
                        continue

                    # Evaluate pairing
                    hr = paired_hr
                    res_kohm = float(res_val)
                    baseline = float(np.median(list(hr_hist))) if len(hr_hist) > 0 else None
                    hr_delta = (hr - baseline) if baseline is not None else 0.0
                    spike = hr_spike_detect(hr_hist, hr)
                    state = classify_resistance(res_kohm)

                    feat = [[float(res_kohm), int(hr), float(baseline) if baseline else 0.0, float(hr_delta)]]
                    try:
                        pred = int(model.predict(feat)[0])
                    except Exception as e:
                        print("Model predict failed, fallback to rule:", e)
                        pred = 1 if (state == "wet" and spike) else 0

                    # require both model agreement and runtime spike & wet state
                    panic = bool(pred) and spike and (state == "wet")

                    ts = time.strftime("%Y-%m-%d %H:%M:%S")
                    print(f"[{ts}] PAIRED -> HR={hr}  RES={res_kohm:.2f}kΩ ({state})  base={baseline} delta={hr_delta} spike={spike} PANIC={panic}")

                    append_log_row([ts, res_kohm, state, hr, baseline, hr_delta, int(spike), pred, int(panic), raw, paired_hr_raw])

                    # if panic:
                    #     try:
                    #         ser.write(FLAG_PANIC)
                    #         print(">>> PANIC SENT b'1\\n' to device. Exiting.")
                    #     except Exception as e:
                    #         print("Failed to write panic flag:", e)
                    #     ser.close()
                    #     break
                    # 
                    
                    if panic:
                        print(">>> PANIC DETECTED — sending 4 panic flags")

                        for i in range(4):
                            try:
                                ser.write(FLAG_PANIC)
                                print(f"[SEND] PANIC FLAG {i+1}/4")
                            except Exception as e:
                                print("Failed to write panic flag:", e)
                            time.sleep(2)

                        print(">>> Waiting 120 seconds before exit...")
                        time.sleep(120)     # <-- this is your 1 minute wait

                        try:
                            ser.close()
                        except:
                            pass

                        print(">>> Exiting now.")
                        break



                    else:
                        try:
                            ser.write(FLAG_NONPANIC)
                        except:
                            pass

                    hr_hist.append(hr)

                else:
                    # ignore other lines (wifi/gps/boot logs)
                    # optional: print short ignored lines for debug
                    # print("IGNORED:", raw)
                    continue

    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        if ser and ser.is_open:
            ser.close()

if __name__ == "__main__":
    main()
