"""Measure the end-to-end latency of the MQTT control loop.

The manuscript stated that "the communication latency was observed to remain
within a few seconds under typical network conditions". Nothing in the project
measured it, so this script does.

It reproduces the loop described in Section II-A: the bedside client publishes
the measured state, a cloud-side service subscribed to that topic runs the ANFIS
controller and publishes the resulting adjustment, and the client receives it.
The round trip therefore contains two broker hops plus one model inference.

Two configurations are measured:
  local   mosquitto on localhost -- broker and inference overhead only,
          with no wide-area transit
  cloud   a public MQTT broker reached over the internet, as a stand-in for a
          cloud-hosted broker; it is a shared test service, so its figures
          include whatever load it is under

Only synthetic values are published, to randomly named topics.

    python measure_mqtt_latency.py [--cloud HOST]
"""
import argparse
import json
import pathlib
import statistics
import time
import uuid
import numpy as np
import torch
import paho.mqtt.client as mqtt
from anfis_model3 import MyANFIS3

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "simulation"
OUT.mkdir(exist_ok=True)
N_MESSAGES = 200
WARMUP = 20


def load(t):
    m = MyANFIS3(outname=f"rate_{t}")
    m.load_state_dict(torch.load(ROOT / "controller" / f"ctrl_{t}.pt", map_location="cpu"))
    m.eval()
    return m


C_FIO2, C_FLOW = load("fio2"), load("flow")


def infer(spo2, rr, fio2):
    x = torch.tensor([[spo2, rr, fio2]], dtype=torch.float32)
    with torch.no_grad():
        return float(C_FIO2(x).item()), float(C_FLOW(x).item())


def run(host, port=1883, label="local"):
    up = f"hfnc/{uuid.uuid4().hex[:12]}/state"
    down = f"hfnc/{uuid.uuid4().hex[:12]}/setting"
    inference_us, roundtrip_ms = [], []
    done = {}

    def on_state(_c, _u, msg):
        """cloud side: run the controller and publish the adjustment"""
        d = json.loads(msg.payload)
        t0 = time.perf_counter()
        rf, rq = infer(d["spo2"], d["rr"], d["fio2"])
        inference_us.append((time.perf_counter() - t0) * 1e6)
        cloud.publish(down, json.dumps({"seq": d["seq"], "d_fio2": rf, "d_flow": rq}))

    def on_setting(_c, _u, msg):
        """device side: the adjustment came back"""
        d = json.loads(msg.payload)
        done[d["seq"]] = time.perf_counter()

    cloud = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"cloud-{uuid.uuid4().hex[:8]}")
    cloud.on_message = on_state
    cloud.connect(host, port, keepalive=30)
    cloud.subscribe(up, qos=1)
    cloud.loop_start()

    device = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"dev-{uuid.uuid4().hex[:8]}")
    device.on_message = on_setting
    device.connect(host, port, keepalive=30)
    device.subscribe(down, qos=1)
    device.loop_start()
    time.sleep(1.5)   # let both subscriptions settle

    rng = np.random.default_rng(42)
    for seq in range(N_MESSAGES + WARMUP):
        payload = {"seq": seq,
                   "spo2": float(rng.uniform(86, 99)),
                   "rr": float(rng.uniform(12, 32)),
                   "fio2": float(rng.uniform(25, 90))}
        sent = time.perf_counter()
        device.publish(up, json.dumps(payload), qos=1)
        deadline = sent + 10.0
        while seq not in done and time.perf_counter() < deadline:
            time.sleep(0.001)
        if seq in done:
            if seq >= WARMUP:
                roundtrip_ms.append((done[seq] - sent) * 1e3)
        time.sleep(0.02)

    for c in (device, cloud):
        c.loop_stop(); c.disconnect()

    if not roundtrip_ms:
        return None
    rt = sorted(roundtrip_ms)
    inf = sorted(inference_us[WARMUP:]) or sorted(inference_us)
    return {"broker": f"{host}:{port}", "label": label,
            "messages": len(rt), "lost": N_MESSAGES - len(rt),
            "roundtrip_ms": {"median": round(statistics.median(rt), 1),
                             "p95": round(rt[int(0.95 * len(rt)) - 1], 1),
                             "max": round(rt[-1], 1)},
            "inference_us": {"median": round(statistics.median(inf), 1),
                             "p95": round(inf[int(0.95 * len(inf)) - 1], 1)}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default="127.0.0.1")
    ap.add_argument("--cloud", default="broker.hivemq.com")
    a = ap.parse_args()

    results = []
    for host, label in ((a.local, "local broker"), (a.cloud, "public cloud broker")):
        print(f"measuring via {label} ({host}) ...", flush=True)
        try:
            r = run(host, label=label)
        except Exception as e:
            print(f"  failed: {type(e).__name__}: {e}")
            continue
        if r is None:
            print("  no replies received")
            continue
        results.append(r)
        print(f"  round trip  median {r['roundtrip_ms']['median']:.1f} ms  "
              f"p95 {r['roundtrip_ms']['p95']:.1f} ms  max {r['roundtrip_ms']['max']:.1f} ms")
        print(f"  inference   median {r['inference_us']['median']:.0f} us  "
              f"({r['messages']} messages, {r['lost']} lost)")

    (OUT / "mqtt_latency.json").write_text(json.dumps(
        {"n_messages": N_MESSAGES, "warmup": WARMUP, "qos": 1, "results": results}, indent=2))
    print(f"\nwrote {OUT}/mqtt_latency.json")
