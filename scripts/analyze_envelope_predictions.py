"""Replay a saved prediction audit, without running a simulator or policy."""
import argparse
from pathlib import Path

from utilities.envelope_prediction_audit import replay_prediction_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Saved audit_inputs.pth')
    parser.add_argument('--output', type=Path, help='Defaults to the input directory')
    args = parser.parse_args()
    output = args.output or args.input.parent
    result = replay_prediction_audit(args.input, output)
    print(f"[Prediction audit] {result['vehicle_contact_events']} vehicle-pair events; "
          f"open {(output/'prediction_audit.html').resolve()}")


if __name__ == '__main__':
    main()
