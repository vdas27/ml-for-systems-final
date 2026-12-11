"""Step 1: draw the month-by-service sample and save it, without training anything.

run.py calls the same code and reuses the saved file, so running this first is optional.
"""
import argparse

from data_source import add_sampling_arguments, sample_months


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_sampling_arguments(parser)
    args = parser.parse_args()
    months = sample_months(args)
    for month, x, labels, _, _ in months:
        print(f"{month}: {len(labels):,} flows, {len(set(labels))} services")


if __name__ == "__main__":
    main()
