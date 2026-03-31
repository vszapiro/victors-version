# Pipe Stress Scoping Tool — ASME NB-3652 Check

A Python command-line tool that evaluates pipe routing geometry against ASME Section III NB-3652 stress limits. This is a **pass/fail scoping tool** — not an optimizer.

## Quick Start

```bash
python -m pipe_stress_checker.main examples/steam_line.json
python -m pipe_stress_checker.main examples/feedwater_line.json --json
```

## Requirements

- Python 3.10+
- numpy

No other external dependencies.

## Usage

```bash
python -m pipe_stress_checker.main <input.json> [--json]
```

- `<input.json>` — Path to the JSON input file defining the pipe geometry, materials, and operating conditions.
- `--json` — (Optional) Also write full results to `<input_basename>_results.json`.

Exit codes:
- `0` — All stress checks pass
- `1` — One or more stress checks fail
- `2` — Input error or runtime error

## Units

**All inputs and internal calculations use: mm, N, MPa, °C.**

The tool does not perform unit conversions. Provide all values in these units.

## Input Format

See `Pipe_Stress_Checker_Agent_Instructions.md` Section 2 for the full JSON schema.

Key points:
- Coordinates define the pipe routing from RPV nozzle weld (first point) to CNV nozzle weld (last point).
- `Sm_MPa` is the ASME design stress intensity — not yield strength. Look it up from ASME BPVC Section II Part D.
- `bend_radius_mm` applies globally to all direction changes. Set to `null` for sharp corners (conservative).

## What This Tool Does

1. Models the pipe as Euler-Bernoulli beam finite elements using the Direct Stiffness Method
2. Applies thermal anchor displacements (RPV/CNV vessel expansion), pipe self-thermal elongation, and deadweight loads
3. Solves for internal forces and moments at every node
4. Checks ASME NB-3652 Equation 9 (primary stress) and Equation 10 (secondary stress) at every node

## What This Tool Does NOT Do

1. **No geometry optimization** — evaluates only, does not suggest improvements
2. **No seismic or dynamic loads** — OBE/SSE not modeled
3. **No fatigue evaluation** — NB-3222.4 not performed
4. **No intermediate supports** — only the two vessel anchors
5. **No Timoshenko beam effects** — Euler-Bernoulli only
6. **No WRC 297 nozzle flexibility** — anchors are rigid (conservative)
7. **No through-wall thermal gradients** — uniform pipe temperature assumed
8. **No nozzle reinforcement check** — NB-3333.2 not evaluated
9. **No creep or relaxation**
10. **Deadweight uses lumped loads only** — no fixed-end moments

This tool is a **scoping instrument**. A passing result means the geometry is likely feasible. A failing result means the geometry needs revision. Full NB-3600 qualification is always required for final design approval.
