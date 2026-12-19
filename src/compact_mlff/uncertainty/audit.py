"""Cross-check role separation, count debits and bind saved predictions to observations."""

import math

from compact_mlff.study.storage import read


def roles_for_seed(out, seed, protocol):
    roles = read(out / str(seed) / "roles.json")
    grouped = {role: {f["group"] for f in rows} for role, rows in roles.items()}
    ids = {role: {f["id"] for f in rows} for role, rows in roles.items()}
    development = grouped["anchors"] | grouped["candidates"]
    if (
        development & (grouped["calibration"] | grouped["validation"])
        or grouped["calibration"] & grouped["validation"]
        or len(grouped["calibration"]) != protocol["calibration_groups"]
        or set().union(*ids.values()) != set(protocol["costs"])
        or sum(map(len, roles.values())) != len(protocol["costs"])
    ):
        raise ValueError("Invalid replay roles")
    return ids


def check_round(protocol, roles, row, index, locked, outcome, comparison):
    prices = protocol["costs"]
    previous = set(locked["train"])
    picked = locked["picked"]
    candidates = (roles["anchors"] | roles["candidates"]) - previous
    billed = previous | set(picked) | roles["calibration"] | roles["validation"]
    expected_cost = math.fsum(prices[k] for k in billed)
    if (
        (not index and previous != roles["anchors"])
        or set(locked["predictions"]) != candidates
        or locked["calls"] != len(billed)
        or not math.isclose(locked["cost"], expected_cost, rel_tol=1e-12)
        or locked["seed"] != row["seed"]
        or locked["strategy"] != row["strategy"]
        or locked["step"] != index
        or len(picked) > protocol["policy"]["budget"]["batch"]
        or set(comparison["experiment"]["validation_ids"]) != roles["validation"]
        or set(comparison["experiment"]["variants"]) != set("ABCD")
    ):
        raise ValueError("Inconsistent acquisition or evaluation contract")
    for step, frame_id in enumerate(picked):
        ranking = [r for r in locked["ranking"] if r["step"] == step]
        if (
            {r["id"] for r in ranking} != candidates
            or len(ranking) != len(candidates)
            or [r["id"] for r in ranking if r["selected"]] != [frame_id]
            or any(r["cost"] != prices[r["id"]] or not math.isfinite(r["score"]) for r in ranking)
        ):
            raise ValueError("Missing or inconsistent candidate scores")
        candidates.remove(frame_id)
        prediction = locked["predictions"][frame_id]
        observation = outcome["observations"][step]
        if (
            prediction["model_id"] != locked["model"]["model_id"]
            or any(observation[k] != v for k, v in prediction.items() if k != "atoms")
            or observation["audit"] != (step < protocol["audit_slots"])
        ):
            raise ValueError("Prediction changed before scoring")


def check_export(out, protocol, rows, winner, passport):
    seed = protocol["seeds"][0]
    row = next(r for r in rows if r["seed"] == seed and r["strategy"] == "intervention")
    folder = out / str(seed) / "intervention" / str(len(row["steps"]) - 1)
    trial = read(folder / "comparison.json")["experiment"]
    chosen = trial["variants"][winner["name"]]
    if (
        trial["winner"] != winner["name"]
        or not chosen["deployable"]
        or chosen["model_sha256"] != winner["sha256"]
        or chosen["train_ids"] != winner["train_ids"]
        or chosen["family"] != passport["model"]["family"]
        or passport["scope"] != "development"
        or passport["accuracy"] != protocol["policy"]["accuracy"]
        or passport["reference"] != protocol["policy"]["methods"]
    ):
        raise ValueError("Export differs from predeclared intervention experiment")
