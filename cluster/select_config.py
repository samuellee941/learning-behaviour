"""Pick attention_impl/compile from the preflight determinism-check results.

Reads a TSV on stdin, one row per probed configuration:

    attention_impl <TAB> compile <TAB> status <TAB> steps_per_s <TAB> bitwise

`status` is `ok` or anything else (errored/timed out -> skipped). `bitwise` is
`True`/`False` (max |delta theta| == 0 between two identical runs).

Rule (brief 04): the fastest bitwise-deterministic configuration wins, unless the
fastest non-deterministic one is more than 2x faster, in which case it wins and its
divergence is logged. `naive` + no compile is the fallback.

Prints shell assignments on stdout (CHOICE_ATTN, CHOICE_COMPILE, CHOICE_SPS,
CHOICE_DET) and the reasoning on stderr. Exit 1 if nothing usable was found.
"""

from __future__ import annotations

import sys

FALLBACK = ("naive", "false")


def parse(lines) -> list[dict]:
    rows = []
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split("\t")
        if len(parts) != 5:
            raise SystemExit(f"malformed result row: {ln!r}")
        attn, comp, status, sps, bitwise = parts
        rows.append(
            {
                "attn": attn,
                "compile": comp,
                "status": status,
                "sps": float(sps) if status == "ok" and sps not in {"", "nan"} else 0.0,
                "det": bitwise.strip().lower() == "true",
            }
        )
    return rows


def choose(rows: list[dict]) -> tuple[dict, str]:
    ok = [r for r in rows if r["status"] == "ok" and r["sps"] > 0]
    if not ok:
        raise SystemExit("preflight: no configuration completed the determinism check")
    det = [r for r in ok if r["det"]]
    fastest = max(ok, key=lambda r: r["sps"])

    if not det:
        fb = [r for r in ok if (r["attn"], r["compile"]) == FALLBACK]
        pick = fb[0] if fb else fastest
        return pick, (
            "no configuration was bitwise deterministic; falling back to "
            f"{pick['attn']}/compile={pick['compile']} (NON-DETERMINISTIC, divergence logged above)"
        )

    best_det = max(det, key=lambda r: r["sps"])
    if not fastest["det"] and fastest["sps"] > 2.0 * best_det["sps"]:
        return fastest, (
            f"fastest overall {fastest['attn']}/compile={fastest['compile']} at {fastest['sps']:.2f} steps/s "
            f"is more than 2x the fastest deterministic {best_det['attn']}/compile={best_det['compile']} "
            f"at {best_det['sps']:.2f} steps/s -> taking the fast NON-DETERMINISTIC one (divergence logged above)"
        )
    return best_det, (
        f"fastest bitwise-deterministic configuration: {best_det['attn']}/compile={best_det['compile']} "
        f"at {best_det['sps']:.2f} steps/s"
    )


def main() -> None:
    rows = parse(sys.stdin)
    pick, why = choose(rows)
    print(f"preflight selection: {why}", file=sys.stderr)
    print(f"CHOICE_ATTN={pick['attn']}")
    print(f"CHOICE_COMPILE={pick['compile']}")
    print(f"CHOICE_SPS={pick['sps']:.4f}")
    print(f"CHOICE_DET={'true' if pick['det'] else 'false'}")


if __name__ == "__main__":
    main()
