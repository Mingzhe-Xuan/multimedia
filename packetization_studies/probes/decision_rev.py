"""024. Prespecified mirrored physical slots, with sign-only replication gates."""
from packetization_studies.audit import require
from . import decision

SOURCES = decision.SOURCES


def measure(source):
    return decision.measure(source, 1)


def thresholds(observed):
    return dict(margin=bool(observed["budget"] > 0), total=bool(observed["total_raw"] > 0),
                joint=bool(observed["J_raw"] > 0))


def summarize(x):
    require(int(x["side"]) == 1, "wrong mirror")
    result = decision.summarize(x)
    if result["strata"] is None:
        ids = decision.INDICES
        clean = x["clean"].reshape(25, 3, 5)[:, :, None, None, :]
        result["strata"] = decision.interventions(x["passed"][..., ids], x["raw"][..., ids]/clean)
    checks = thresholds(result["strata"])
    result.update(checks=checks, decision=all(checks.values()))
    return result
