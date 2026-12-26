# simulator

Project-specific simulator layer on top of the upstream `leisaac` package: the
task configurations, the shared single-arm Franka template, randomization
events, scene assets, the state machines (`simulator.datagen.state_machine`),
the keyboard device (`simulator.devices`), the LeRobot recorder used for
every dataset (`simulator.utils.lerobot_recorder`), which adds the
verification columns (`object_position.*`, `lighting.*`, `object_color.*`, read
from the scene by `simulator.utils.scene_factors`), and the rollout log
(`simulator.utils.rollout_log`).

Versions of the demonstrators and recording options: [Methods](../../docs/methods.md)
