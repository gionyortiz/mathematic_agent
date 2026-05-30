"""Command-line interface for the Math Agent.

Examples:
    math-agent solve "derivative of sin(x)"
    math-agent solve "12*(3+4)"
    math-agent derivative "x**3 + 2*x" --symbol x
    math-agent orbit velocity 6771000
    math-agent rsa demo "Hi"
"""

from __future__ import annotations

import argparse
import json
import sys

from .integration.agent import MathAgent


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="math-agent", description="Full-spectrum math agent.")
    parser.add_argument("--mode", default="engineer", help="Personality mode.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_solve = sub.add_parser("solve", help="Natural-language solve.")
    p_solve.add_argument("query", help="The problem in plain language.")

    p_classify = sub.add_parser("classify", help="Show which module a query routes to.")
    p_classify.add_argument("query")

    p_der = sub.add_parser("derivative", help="Differentiate an expression.")
    p_der.add_argument("expression")
    p_der.add_argument("--symbol", default="x")
    p_der.add_argument("--order", type=int, default=1)

    p_int = sub.add_parser("integral", help="Integrate an expression.")
    p_int.add_argument("expression")
    p_int.add_argument("--symbol", default="x")
    p_int.add_argument("--lower", type=float, default=None)
    p_int.add_argument("--upper", type=float, default=None)

    p_orbit = sub.add_parser("orbit", help="Orbital mechanics.")
    p_orbit.add_argument("op", choices=["velocity", "period", "escape", "hohmann"])
    p_orbit.add_argument("values", nargs="+", type=float, help="Radii / axes in meters.")

    p_rsa = sub.add_parser("rsa", help="RSA demo.")
    p_rsa.add_argument("op", choices=["demo"])
    p_rsa.add_argument("text")
    p_rsa.add_argument("--bits", type=int, default=256)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    agent = MathAgent(mode=args.mode)

    if args.command == "solve":
        print(agent.solve(args.query))
    elif args.command == "classify":
        print(json.dumps(agent.classify(args.query), indent=2))
    elif args.command == "derivative":
        print(agent.calculus.derivative(args.expression, args.symbol, args.order))
    elif args.command == "integral":
        print(agent.calculus.integral(args.expression, args.symbol, args.lower, args.upper))
    elif args.command == "orbit":
        om = agent.orbital
        if args.op == "velocity":
            print(f"{om.orbital_velocity(args.values[0]):.2f} m/s")
        elif args.op == "period":
            print(f"{om.orbital_period(args.values[0]):.2f} s")
        elif args.op == "escape":
            print(f"{om.escape_velocity(args.values[0]):.2f} m/s")
        elif args.op == "hohmann":
            print(json.dumps(om.hohmann_transfer(args.values[0], args.values[1]), indent=2))
    elif args.command == "rsa":
        keys = agent.rsa.generate_keys(bits=args.bits)
        cipher = agent.rsa.encrypt_text(args.text, keys.public)
        plain = agent.rsa.decrypt_text(cipher, keys.private)
        print(json.dumps({
            "public_key": keys.public,
            "cipher": cipher,
            "recovered": plain,
        }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
