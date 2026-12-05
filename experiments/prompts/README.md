# Prompt profiles

`scene_only_mode_descriptor_v1.txt` is the default prompt for new live VLM
runs. It names neither a dataset nor a scene type and contains no example prior
or expected class behaviour. At runtime the selector appends only the frame
index, target class, and configured candidate-mode definitions.

`scene_only_paramgen_v1.txt` applies the same scene-only rule to the bounded
full-parameter ablation. It lists accepted field names but provides no numeric
example or expected mode preference. This profile is not the default method in
the paper; it exists for the explicitly labelled full-parameter ablation.

Every selector CSV and `/vlm/decision` message records the resolved prompt
source and SHA-256 digest. This makes prompt changes part of experiment
provenance instead of an implicit launch-file detail.

Use the live condition to generate a new decision archive. Use the replay
condition when several methods should consume an identical sequence of
semantic decisions. The repository-level README describes the corresponding
command and artifact contract.
