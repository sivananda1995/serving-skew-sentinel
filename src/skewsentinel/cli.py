"""The command line. Four verbs and an exit code a CI job can act on.

    sentinel audit    --spec specs/fraud.yaml --scenario unit_seconds_ms
    sentinel parity   --spec specs/fraud.yaml --scenario clean --json
    sentinel arbitrate --spec specs/fraud.yaml --scenario short_window
    sentinel explain  --spec specs/fraud.yaml --scenario slot_swap

Exit codes are the interface, so they are fixed: 0 means nothing blocking, 1 means a blocking
finding,
2 means the invocation was wrong, 3 means a side could not be built. A gate that cannot tell "the
model
is being fed the wrong features" from "the tool is broken" is a gate somebody switches off.

`--fail-on` exists because the right gate is not the same in every repository. A team that has just
turned this on wants blocking findings only; a team with a clean baseline wants warnings too. Both
are
reasonable, and neither should require reading the source to work out.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np

from .audit import audit
from .errors import (
    AttributionError,
    ModelError,
    ReplayError,
    SentinelError,
    SpecError,
    StoreError,
)
from .findings import BLOCKING, WARNING
from .report import render_html, render_markdown, write
from .spec import ModelSpec
from .version import __version__


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _load_case(args):
    """The world, the model, and the scenario's configuration.

    The scenario registry lives outside the package, in `skews/`, because it is fixture rather than
    library: a real deployment points the tool at its own pipelines instead. Importing it lazily
    keeps
    that boundary visible.
    """
    import sys as _sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    if str(root) not in _sys.path:
        _sys.path.insert(0, str(root))
    from skews import SCENARIOS, build_case, fit_model, world  # noqa: PLC0415

    if args.scenario not in SCENARIOS:
        raise SpecError(
            f"unknown scenario {args.scenario!r}; known: {', '.join(sorted(SCENARIOS))}"
        )
    spec = ModelSpec.load(args.spec)
    store, requests = world(seed=args.seed)
    model, labels, _ = fit_model(store, requests, spec)
    scenario, stream, use_spec = build_case(args.scenario, store, requests, spec)
    return store, stream, use_spec, model, labels, scenario


def cmd_audit(args) -> int:
    store, stream, spec, model, labels, scenario = _load_case(args)
    result = audit(
        store, stream, spec, model,
        offline_config=scenario.offline, online_config=scenario.online,
        labels=labels if args.labels else None,
        referee_sample=None if args.referee_sample == 0 else args.referee_sample,
        attribution_sample=args.attribution_sample,
        drift=not args.no_drift,
        seed=args.seed,
    )
    payload = result.to_json()

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    else:
        _print_audit(payload, scenario)

    if args.out:
        write(args.out, json.dumps(payload, indent=2, sort_keys=True, default=str))
    if args.markdown:
        write(args.markdown, render_markdown(payload))
    if args.html:
        offline = model.score(result.replay.offline).probability
        online = model.score(result.replay.online).probability
        deltas = list(np.asarray(online - offline, dtype=float))
        write(args.html, render_html(payload, _now(), __version__, deltas=deltas))

    if args.fail_on == "none":
        return 0
    if args.fail_on == "warning":
        return 1 if any(finding["severity"] in (BLOCKING, WARNING)
                        for finding in payload["findings"]) else 0
    return result.exit_code


def _print_audit(payload: dict, scenario) -> None:
    impact = payload["impact"]
    print(f"verdict:  {payload['verdict']}   (scenario {scenario.slug})")
    print(
        f"requests: {impact['rows']:,}   features disagreeing: "
        f"{sum(1 for item in payload['parity'] if item['mismatches'])}"
        f" of {len(payload['parity'])}"
    )
    print(
        f"decisions:{impact['flips']:>6,} changed ({impact['flip_rate'] * 100:.2f}%)   "
        f"{impact['flips_up']} up, {impact['flips_down']} down   "
        f"threshold {impact['threshold']:.4f}"
    )
    if impact.get("offline_auc") is not None:
        print(f"auc:      training {impact['offline_auc']}   serving {impact['online_auc']}   "
              f"gap {impact['auc_gap']:+.4f}")
    arbitration = payload["arbitration"]
    ran = f"{arbitration['rows']} row(s)" if arbitration["ran"] else "not run"
    print(f"referee:  {ran}   drift: {payload['discriminator']['quadrant']}")
    for finding in payload["findings"]:
        mark = {"blocking": "[x]", "warning": "[!]", "expected": "[.]"}[finding["severity"]]
        side = f" ({finding['blamed_side']} deviates)" if finding.get("blamed_side") else ""
        print(f"{mark} {finding['cause']}{side}: {finding['headline']}")
    if not payload["findings"]:
        print("ok:       every feature agrees within its declared tolerance")
    attribution = payload.get("attribution")
    if attribution and attribution.get("shapley"):
        top = attribution["shapley_top"]
        print(f"blame:    {top} carries {attribution['shapley'][top]:+.5f} of the "
              f"{attribution['mean_total_delta']:+.5f} mean score gap (exact Shapley)")
        if not attribution["top_agrees"]:
            print(f"warning:  one-at-a-time attribution names {attribution['one_at_a_time_top']} "
                  "instead, and its parts do not sum to the whole")
    elif payload.get("attribution_error"):
        print(f"blame:    not attributed ({payload['attribution_error'][:80]}...)")


def cmd_parity(args) -> int:
    store, stream, spec, model, labels, scenario = _load_case(args)
    result = audit(store, stream, spec, model, offline_config=scenario.offline,
                   online_config=scenario.online, labels=labels if args.labels else None,
                   referee_sample=None, drift=False, seed=args.seed)
    payload = result.to_json()
    if args.json:
        print(json.dumps(payload["parity"], indent=2, sort_keys=True, default=str))
        return 0
    print(f"{'feature':26} {'unit':13} {'differing':>10} {'share':>8} {'max diff':>12}  ratio")
    for item in sorted(payload["parity"], key=lambda entry: -entry["mismatch_rate"]):
        ratio = "n/a" if item["median_ratio"] is None else f"{item['median_ratio']:.6g}"
        print(f"{item['feature']:26} {item['unit']:13} {item['mismatches']:>10,} "
              f"{item['mismatch_rate'] * 100:>7.1f}% {item['max_abs_diff']:>12.6g}  {ratio}")
    return 0


def cmd_arbitrate(args) -> int:
    """Which side deviates from the declared semantics, feature by feature."""
    store, stream, spec, model, labels, scenario = _load_case(args)
    result = audit(store, stream, spec, model, offline_config=scenario.offline,
                   online_config=scenario.online, labels=labels if args.labels else None,
                   referee_sample=args.referee_sample or 200, drift=False, seed=args.seed)
    payload = result.to_json()
    if args.json:
        print(json.dumps(payload["arbitration"], indent=2, sort_keys=True, default=str))
        return 0
    verdicts = payload["arbitration"]["verdicts"]
    print(f"arbitrated {payload['arbitration']['rows']} request(s) against specs/fraud.yaml "
          f"semantics\n")
    print(f"{'feature':26} {'training':>9} {'serving':>9}  deviating side")
    for name, verdict in verdicts.items():
        print(f"{name:26} {verdict['training_matches_spec'] * 100:>8.1f}% "
              f"{verdict['serving_matches_spec'] * 100:>8.1f}%  {verdict['deviating_side']}")
    return 0


def cmd_explain(args) -> int:
    """Attribute the score gap to features, exactly and cheaply, and show the difference."""
    store, stream, spec, model, labels, scenario = _load_case(args)
    result = audit(store, stream, spec, model, offline_config=scenario.offline,
                   online_config=scenario.online, labels=labels if args.labels else None,
                   referee_sample=None, drift=False,
                   attribution_sample=args.attribution_sample, seed=args.seed)
    payload = result.to_json()
    attribution = payload.get("attribution")
    if args.json:
        print(json.dumps(attribution or {"error": payload.get("attribution_error")}, indent=2,
                         sort_keys=True, default=str))
        return 0
    if not attribution or not attribution.get("shapley"):
        print(payload.get("attribution_error")
              or "nothing to attribute: the two paths produced the same vector")
        return 0
    print(f"mean score gap {attribution['mean_total_delta']:+.6f} over {attribution['rows']} "
          f"sampled request(s)\n")
    print(f"{'feature':26} {'exact shapley':>14} {'one at a time':>14} {'difference':>12}")
    for name in sorted(attribution["shapley"], key=lambda key: -abs(attribution["shapley"][key])):
        exact = attribution["shapley"][name]
        cheap = attribution["one_at_a_time"].get(name, 0.0)
        print(f"{name:26} {exact:>+14.6f} {cheap:>+14.6f} {cheap - exact:>+12.6f}")
    print(f"\nexact sums to {attribution['shapley_sum']:+.6f}, which is the whole gap by "
          f"construction")
    print(f"one at a time sums to {attribution['one_at_a_time_sum']:+.6f}, missing it by "
          f"{attribution['additivity_error']:.6f}")
    if not attribution["top_agrees"]:
        print(f"the two methods disagree about the top feature: {attribution['shapley_top']} "
              f"against {attribution['one_at_a_time_top']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sentinel",
        description=("Find training and serving skew, name its cause, say which side deviates from "
                     "the declared semantics, and cost it in decisions."),
    )
    parser.add_argument("--version", action="version", version=f"skewsentinel {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--spec", default="specs/fraud.yaml", help="path to the feature spec")
    common.add_argument("--scenario", default="clean",
                        help="which injected skew to replay; see skews/scenarios.py")
    common.add_argument("--seed", type=int, default=20260818)
    common.add_argument("--labels", action="store_true",
                        help="also report AUC on both feature sets, which needs the labels")
    common.add_argument("--json", action="store_true", help="print the payload as json")
    common.add_argument("--attribution-sample", type=int, default=300)
    common.add_argument("--referee-sample", type=int, default=200,
                        help="requests to arbitrate against the declared semantics; 0 to skip")

    audit_parser = sub.add_parser("audit", parents=[common],
                                  help="the whole pass: parity, impact, arbitration, drift, blame")
    audit_parser.add_argument("--no-drift", action="store_true")
    audit_parser.add_argument("--markdown")
    audit_parser.add_argument("--html")
    audit_parser.add_argument("--out")
    audit_parser.add_argument("--fail-on", choices=("none", "warning", "blocking"),
                              default="blocking")
    audit_parser.set_defaults(func=cmd_audit)

    parity = sub.add_parser("parity", parents=[common],
                            help="per-feature agreement, the cheapest question")
    parity.set_defaults(func=cmd_parity)

    arbitrate = sub.add_parser("arbitrate", parents=[common],
                               help="which side deviates from the declared semantics")
    arbitrate.set_defaults(func=cmd_arbitrate)

    explain = sub.add_parser("explain", parents=[common],
                             help="attribute the score gap, exactly and cheaply")
    explain.set_defaults(func=cmd_explain)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (StoreError, ReplayError, ModelError) as exc:
        print(f"sentinel: cannot build a side: {exc}", file=sys.stderr)
        return 3
    except (SpecError, AttributionError) as exc:
        print(f"sentinel: {exc}", file=sys.stderr)
        return 2
    except SentinelError as exc:  # pragma: no cover - defensive
        print(f"sentinel: {exc}", file=sys.stderr)
        return 2


def run(argv: list[str] | None = None) -> None:
    """The console-script entry point.

    A plain wrapper today. It exists as a seam because the previous project in this series learned
    the
    hard way that an exit code is an interface: a dependency that aborts during interpreter shutdown
    can rewrite the code a CLI decided on, and the fix belongs at the boundary rather than scattered
    through the commands. `tests/test_exit_codes.py` runs the installed command in a loop and
    asserts
    the documented code every time, which is the only kind of test that catches that class of bug.
    """
    code = main(argv)
    sys.stdout.flush()
    sys.stderr.flush()
    raise SystemExit(code)


if __name__ == "__main__":  # pragma: no cover
    run()
