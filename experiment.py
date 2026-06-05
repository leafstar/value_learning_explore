"""Compatibility wrapper for the archived value-learning experiment.

The main entrypoint is now ``value_experiment.py``.  Keeping this wrapper means
older commands such as ``python experiment.py`` still run the same experiment.
"""

from value_experiment import main


if __name__ == "__main__":
    main()
