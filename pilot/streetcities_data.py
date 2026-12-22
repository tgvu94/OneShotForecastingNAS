"""The sets of Survey/experiments/streetcities-plan.md (Section 3) in the dataset form of BasicTS, from the raw files of the two portals."""
import argparse, hashlib, io, json, os, pickle, zipfile
from pathlib import Path

import numpy as np
import pandas as pd

YEAR = 2025
STEPS = 96
DAYS = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31", freq="D")
T = len(DAYS) * STEPS
MIN_VALID = 0.9
NEIGHBOURS = 8
SETTINGS = {"INPUT_LEN": 12, "OUTPUT_LEN": 12, "TRAIN_VAL_TEST_RATIO": [0.6, 0.2, 0.2], "NORM_EACH_CHANNEL": False,
            "RESCALE": True, "METRICS": ["MAE", "RMSE", "MAPE"], "NULL_VAL": 0.0}
SETS = {"melbourne_inner": {"municipalities": ["MBN", "YRA", "PTP", "STO"], "daily_files": 365},
        "surrey_approaches": {"daily_files": 364}}


def raw_dir(source):
    return Path(os.environ["NAS_DATA_ROOT"]) / source / "raw"


def out_dir(name):
    return Path(os.environ["NAS_ROOT"]) / "BasicTS" / "datasets" / name.upper()


def melbourne(spec):
    raw = raw_dir("victoria_signals")
    sites = pd.read_csv(raw / "victorian_traffic_signals.csv", encoding="utf-8-sig", dtype=str)
    sites = sites[sites["MUNICIPALITY"].isin(spec["municipalities"]) & (sites["TYPE"] == "INT")].drop_duplicates("SITE_NO")
    listed = len(sites)
    sites = sites.assign(lat=pd.to_numeric(sites["LATITUDE"], errors="coerce"), lon=pd.to_numeric(sites["LONGITUDE"], errors="coerce")).dropna(subset=["lat", "lon"])
    wanted = {s.encode() for s in sites["SITE_NO"]}
    volume = [f"V{i:02d}" for i in range(STEPS)]
    day_of = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(DAYS)}
    keys, days, values, files, other_year = [], [], [], 0, 0
    for archive in sorted(raw.glob(f"traffic_signal_volume_data_*_{YEAR}.zip")):
        with zipfile.ZipFile(archive) as z:
            for member in sorted(n for n in z.namelist() if n.endswith(".csv")):
                with z.open(member) as f:
                    head = f.readline().lstrip(b"\xef\xbb\xbf")
                    assert head.startswith(b"NB_SCATS_SITE,"), (archive.name, member, head[:40])
                    rows = [line for line in f if line.split(b",", 1)[0] in wanted]
                files += 1
                if not rows:
                    continue
                frame = pd.read_csv(io.BytesIO(head + b"".join(rows)), usecols=["NB_SCATS_SITE", "QT_INTERVAL_COUNT", "NB_DETECTOR"] + volume)
                day = frame["QT_INTERVAL_COUNT"].astype(str).str[:10].map(day_of)
                ok = day.notna().to_numpy()
                other_year += int((~ok).sum())
                v = frame[volume].to_numpy(dtype=np.float64)
                v = np.where(np.isfinite(v) & (v >= 0), v, -1)
                assert v.max() < 2 ** 15 and frame["NB_DETECTOR"].max() < 1000, (member, v.max())
                keys.append((frame["NB_SCATS_SITE"].to_numpy(dtype=np.int64) * 1000 + frame["NB_DETECTOR"].to_numpy(dtype=np.int64))[ok])
                days.append(day.to_numpy()[ok].astype(np.int64))
                values.append(v[ok].astype(np.int16))
    keys, days, values = np.concatenate(keys), np.concatenate(days), np.concatenate(values)
    detectors, row = np.unique(keys, return_inverse=True)
    _, first = np.unique(row * len(DAYS) + days, return_index=True)                # the first row of a detector and a day is used
    counts = np.full((len(detectors), len(DAYS), STEPS), -1, dtype=np.int16)
    counts[row[first], days[first]] = values[first]
    meta = sites.assign(node=sites["SITE_NO"].astype(int)).set_index("node")[["SITE_NAME", "MUNICIPALITY", "lat", "lon"]]
    facts = {"daily_files": files, "sites_of_the_rule": listed, "sites_with_coordinates": len(sites), "sites_in_the_files": len(np.unique(detectors // 1000)),
             "detector_rows": len(row), "repeated_detector_rows": len(row) - len(first), "rows_of_another_year": other_year}
    return counts.reshape(len(detectors), T), detectors // 1000, meta, facts


def surrey(spec):
    raw = raw_dir("surrey_loops")
    loops = pd.DataFrame([{**f["attributes"], "lon": f["geometry"]["x"], "lat": f["geometry"]["y"]}
                          for page in sorted(raw.glob("traffic_loops_page*.json")) for f in json.loads(page.read_text())["features"]])
    listed = len(loops)
    loops = loops.assign(LOOP_ID=loops["LOOP_ID"].str.strip(), direction=loops["LANE_DIRECTION"].str.strip().str.upper())
    loops = loops[loops["direction"].isin(["NB", "SB", "EB", "WB"])].dropna(subset=["INTERSECTION_ID"]).drop_duplicates("LOOP_ID").reset_index(drop=True)
    names, node_of = np.unique((loops["INTERSECTION_ID"].astype(int).astype(str) + "_" + loops["direction"]).to_numpy(), return_inverse=True)
    row_of = pd.Series(np.arange(len(loops)), index=loops["LOOP_ID"])
    counts = np.full((len(loops), T), -1, dtype=np.int16)
    seen = np.zeros((len(loops), T), dtype=bool)
    files = repeats = unread = 0
    with zipfile.ZipFile(raw / f"TrafficLoopCounts_{YEAR}.zip") as z:
        for member in sorted(n for n in z.namelist() if n.endswith(".csv")):
            frame = pd.read_csv(z.open(member), dtype=str, encoding="utf-8-sig")
            frame.columns = [c.strip() for c in frame.columns]
            files += 1
            frame = frame.assign(LOOP_ID=frame["LOOP_ID"].str.strip())
            frame = frame[frame["LOOP_ID"].isin(row_of.index)]
            stamp = pd.to_datetime(frame["DATETIME"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
            ok = (stamp.notna() & (stamp.dt.year == YEAR) & (stamp.dt.minute % 15 == 0) & (stamp.dt.second == 0)).to_numpy()
            assert ok.mean() > 0.99, (member, float(ok.mean()))
            unread += int((~ok).sum())
            frame, stamp = frame[ok], stamp[ok]
            s = ((stamp.dt.normalize() - DAYS[0]).dt.days * STEPS + stamp.dt.hour * 4 + stamp.dt.minute // 15).to_numpy(dtype=np.int64)
            r = row_of[frame["LOOP_ID"]].to_numpy(dtype=np.int64)
            c = pd.to_numeric(frame["TRAFFIC_COUNT"], errors="coerce").to_numpy(dtype=np.float64)
            c = np.where(np.isfinite(c) & (c >= 0), c, -1)
            assert c.max() < 2 ** 15, (member, c.max())
            _, first = np.unique(r * T + s, return_index=True)                    # the first row of a loop and a step is used
            first = first[~seen[r[first], s[first]]]
            repeats += len(r) - len(first)
            counts[r[first], s[first]] = c[first]
            seen[r[first], s[first]] = True
    daily = counts.reshape(len(loops), len(DAYS), STEPS)
    zero_days = (daily <= 0).all(2) & (daily == 0).any(2)
    daily[zero_days] = -1
    meta = loops.assign(node=node_of).groupby("node").agg(INTERSECTION_ID=("INTERSECTION_ID", "first"), direction=("direction", "first"),
                                                         INTERSECTION_NAME=("INTERSECTION_NAME", "first"), lat=("lat", "mean"), lon=("lon", "mean"))
    meta.insert(0, "approach", names)
    facts = {"daily_files": files, "loops_of_the_inventory": listed, "loops_with_an_approach": len(loops), "approaches_of_the_inventory": len(names),
             "loops_in_the_files": int(seen.any(1).sum()), "repeated_rows": repeats, "rows_with_no_step_of_the_year": unread, "loop_days_of_zeros_only": int(zero_days.sum())}
    return counts, node_of, meta, facts


READERS = {"melbourne_inner": melbourne, "surrey_approaches": surrey}


def nodes_from(counts, node_of):
    valid = counts >= 0
    in_use = valid.mean(1) >= MIN_VALID
    nodes = np.unique(node_of[in_use])
    value = np.zeros((T, len(nodes)), dtype=np.float32)
    present = np.zeros((T, len(nodes)), dtype=bool)
    used = np.zeros(len(nodes), dtype=int)
    for j, node in enumerate(nodes):
        pick = np.flatnonzero(in_use & (node_of == node))
        used[j] = len(pick)
        present[:, j] = valid[pick].all(0)
        value[:, j] = np.where(present[:, j], counts[pick].astype(np.int32).sum(0), 0)
    keep = present.mean(0) >= MIN_VALID
    facts = {"detectors": len(counts), "detectors_in_use": int(in_use.sum()), "nodes_with_a_detector_in_use": len(nodes), "nodes": int(keep.sum())}
    return nodes[keep], value[:, keep], present[:, keep], used[keep], facts


def distances(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    h = np.sin((la[:, None] - la[None]) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la[None]) * np.sin((lo[:, None] - lo[None]) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def adjacency(lat, lon):
    d = distances(lat, lon)
    far = d + np.diag(np.full(len(d), np.inf))                                     # approaches of one intersection are at a distance of zero
    link = np.zeros(d.shape, dtype=bool)
    link[np.arange(len(d))[:, None], np.argsort(far, 1)[:, :NEIGHBOURS]] = True
    link |= link.T
    w = np.where(link, np.exp(-(d / d[link].std()) ** 2), 0.0)
    np.fill_diagonal(w, 1.0)
    return w.astype(np.float32)


def write(name):
    counts, node_of, meta, facts = READERS[name](SETS[name])
    if facts["daily_files"] != SETS[name]["daily_files"]:
        raise SystemExit(f"{facts['daily_files']} daily files, {SETS[name]['daily_files']} expected")
    nodes, value, present, used, more = nodes_from(counts, node_of)
    meta = meta.loc[nodes].assign(detectors_in_use=used, share_of_steps_present=present.mean(0).round(4))
    out = out_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    fp = np.memmap(out / "data.dat", dtype="float32", mode="w+", shape=(T, len(nodes), 3))
    fp[:, :, 0] = value
    fp[:, :, 1] = ((np.arange(T) % STEPS) / STEPS)[:, None]
    fp[:, :, 2] = (np.repeat(DAYS.dayofweek.values, STEPS) / 7)[:, None]
    fp.flush()
    desc = {"name": name.upper(), "domain": "traffic volume", "shape": [T, len(nodes), 3], "num_time_steps": T, "num_nodes": len(nodes), "num_features": 3,
            "feature_description": ["traffic volume", "time of day", "day of week"], "has_graph": True, "frequency (minutes)": 15, "regular_settings": SETTINGS}
    (out / "desc.json").write_text(json.dumps(desc, indent=4))
    with open(out / "adj_mx.pkl", "wb") as f:
        pickle.dump(adjacency(meta["lat"].to_numpy(), meta["lon"].to_numpy()), f)
    np.save(out / "present.npy", present)
    meta.to_csv(out / "nodes.csv")
    (out / "build.json").write_text(json.dumps({**facts, **more}, indent=2))
    print(f"wrote {out}")


def check(name):
    from scipy.sparse.csgraph import connected_components
    out = out_dir(name)
    n_t, n, c = json.loads((out / "desc.json").read_text())["shape"]
    flow = np.asarray(np.memmap(out / "data.dat", dtype="float32", mode="r", shape=(n_t, n, c))[:, :, 0])
    present = np.load(out / "present.npy")
    meta = pd.read_csv(out / "nodes.csv")
    with open(out / "adj_mx.pkl", "rb") as f:
        adj = pickle.load(f)
    assert n_t == T and present.shape == (n_t, n) and adj.shape == (n, n) and len(meta) == n and not flow[~present].any()
    test = int(n_t * 0.8)
    rows = np.arange(test + 12, n_t - 11, 4)
    target = flow[rows[:, None] + np.arange(12)[None]].astype(np.float64)
    nearest = (distances(meta["lat"].to_numpy(), meta["lon"].to_numpy()) + np.diag(np.full(n, np.inf))).min(1)
    sha = hashlib.sha1()
    with open(out / "data.dat", "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            sha.update(blk)
    print(json.dumps({**json.loads((out / "build.json").read_text()), "shape": [n_t, n, c],
                      "share_of_steps_absent": round(float(1 - present.mean()), 4), "share_of_steps_absent_in_the_test_part": round(float(1 - present[test:].mean()), 4),
                      "share_of_zeros_at_present_steps": round(float((flow[present] == 0).mean()), 4), "mean_volume_at_present_steps": round(float(flow[present].mean()), 2),
                      "masked_mae_of_the_last_input_value_test": round(float(np.abs(target - flow[rows - 1][:, None])[target != 0].mean()), 3),
                      "parts_of_the_graph": int(connected_components(adj > 0, directed=False)[0]), "links_per_node": round(float((adj > 0).sum(1).mean() - 1), 2),
                      "largest_distance_to_the_nearest_node_km": round(float(nearest.max()), 3), "sha1_of_data_dat": sha.hexdigest()}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", required=True, choices=sorted(SETS))
    ap.add_argument("--write", action="store_true", help="write the folder from the raw files; without it, check the folder that exists")
    args = ap.parse_args()
    if args.write:
        write(args.set)
    check(args.set)
