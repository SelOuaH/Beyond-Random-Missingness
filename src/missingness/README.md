# Missingness Generation

This directory contains the missing-data generation procedures used in the study *Beyond Random Missingness: Evaluating Time-Series Imputation under Diverse Missingness Patterns in Beehive IoT Sensors*.

## Missingness Patterns

The experimental benchmark considers five missingness patterns:

1. **Random:** Individual observations are removed at randomly selected positions.
2. **Periodic:** Missing observations are distributed at approximately regular temporal intervals.
3. **Block:** Contiguous missing-data intervals are introduced using sensor-specific block durations.
4. **Sensor dropout:** A single extended sequence of consecutive observations is removed to simulate sensor unavailability.
5. **Mixed:** Approximately 40% random, 30% block and 30% periodic missingness.

## Experimental Configuration

The test benchmark uses six nominal missingness rates: 5%, 10%, 20%, 30%, 40% and 50%.

Three missingness seeds are used: 42, 123 and 2024.

The evaluation includes 270 fixed test datasets across three sensors, five missingness patterns, six rates and three seeds.

Training and validation masks use random missingness only, with rates of 5%, 10%, 20% and 30%.

All methods must use identical test masks to ensure comparability.

## Reproducibility Requirements

- Preserve complete ground-truth observations separately.
- Record both requested and achieved missingness rates.
- Preserve chronological data partitions.
- Prevent any modifications to originally observed values.
- Use fixed random seeds for reproducible missingness generation.
- Exclude the test benchmark from model development and hyperparameter selection.

## Implementation

The original missingness-generation implementation will be incorporated after verification against the final experimental protocol.
