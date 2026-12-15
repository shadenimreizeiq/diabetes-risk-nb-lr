Historical experiments only

tree_training_original.py preserves the earlier Random Forest / Gradient Boosting
training source. Its relative imports refer to the old src layout, so this is a
source archive rather than an active command. The main entry point no longer
runs tree models. Existing outputs/quick and outputs/feature_analysis remain
historical, exploratory results; they are not new nested-CV performance estimates.

The earlier feature analysis remains reproducible via python -m src.analyze_features.
It is outside the frozen final evaluation workflow.
