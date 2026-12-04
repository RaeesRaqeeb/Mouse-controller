# Graph Report - Mouse controller  (2026-12-04)

## Corpus Check
- 24 files · ~21,777 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 2, .command 1)

## Summary
- 465 nodes · 1478 edges · 19 communities (11 shown, 8 thin omitted)
- Extraction: 79% EXTRACTED · 21% INFERRED · 0% AMBIGUOUS · INFERRED: 312 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `e1b0fad9`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- OneEuroFilter
- test_core.py
- GestureEngine
- HandObservation
- two_hand_gestures.py
- two_hand_gestures.py
- SystemActionType
- install_voice_daemon.sh
- voice_commands.py
- main
- SystemActionType
- app.py
- mouse-controller

## God Nodes (most connected - your core abstractions)
1. `TwoHandGestureEngine` - 54 edges
2. `main()` - 51 edges
3. `SystemActionType` - 45 edges
4. `AssignedHands` - 39 edges
5. `LinuxSystemRouter` - 35 edges
6. `SystemAction` - 34 edges
7. `Driver` - 33 edges
8. `GestureEngine` - 33 edges
9. `main()` - 28 edges
10. `ActionType` - 25 edges

## Surprising Connections (you probably didn't know these)
- `Current demo limitations` --references--> `extract_features()`  [INFERRED]
  README.md → gestures.py
- `Current demo limitations` --references--> `FingerStateDetector`  [INFERRED]
  README.md → gestures.py
- `Current demo limitations` --references--> `parse_voice_command()`  [INFERRED]
  README.md → voice_commands.py
- `Current demo limitations` --references--> `VoiceCommandListener`  [INFERRED]
  README.md → voice_commands.py
- `Driver` --uses--> `GestureConfig`  [INFERRED]
  tests/test_core.py → gestures.py

## Import Cycles
- None detected.

## Communities (19 total, 8 thin omitted)

### Community 0 - "OneEuroFilter"
Cohesion: 0.06
Nodes (22): LowPassFilter, OneEuroFilter, Air Mouse · Gesture HCI, Current demo limitations, Files, Gestures, Headless / voice daemon, Knowing where your hand is while using other apps (+14 more)

### Community 1 - "test_core.py"
Cohesion: 0.14
Nodes (36): smoothing_factor(), ActionType, FSMState, GestureEvent, to_pixel_landmarks(), Driver, test_depth_invariant_normalisation(), test_drag_start_does_not_jump() (+28 more)

### Community 2 - "GestureEngine"
Cohesion: 0.11
Nodes (6): GestureConfig, GestureEngine, test_roi_follows_hand_origin(), test_roi_mapping_corners(), test_roi_sits_bottom_center(), test_update_config_propagates_to_filters()

### Community 4 - "HandObservation"
Cohesion: 0.18
Nodes (12): HandTracker, _centroid(), HandObservation, _near(), _relabel(), RoleAssigner, selfie_hand_label(), _hand() (+4 more)

### Community 5 - "two_hand_gestures.py"
Cohesion: 0.19
Nodes (6): _dist(), extract_features(), FingerStateDetector, normalized_distance(), palm_scale(), test_finger_states()

### Community 6 - "two_hand_gestures.py"
Cohesion: 0.14
Nodes (41): HandFeatures, AssignedHands, make_hand(), _crossed_index_obs(), _obs(), _pose_obs(), test_both_index_fingers_forming_x_closes_tab(), test_index_thumb_pinch_drag_only_after_hold() (+33 more)

### Community 7 - "SystemActionType"
Cohesion: 0.16
Nodes (14): LinuxSystemRouter, test_adopt_gate_baseline_before_set_volume(), test_app_switch_holds_super_and_taps_tab(), test_close_tab_uses_ctrl_w(), test_current_volume_parses_pactl_percent(), test_gnome_workspace_uses_super_page(), test_launcher_toggle_prefers_uinput_when_available(), test_launcher_toggle_uses_super_key() (+6 more)

### Community 9 - "voice_commands.py"
Cohesion: 0.07
Nodes (21): ensure_hand_model(), mic_banner(), prepare_linux_display(), _xauth_mit_cookie(), test_listener_poll_drains_events(), test_parse_rejects_low_confidence_text(), test_parse_short_sleep_phrase(), test_parse_short_wake_phrase() (+13 more)

### Community 10 - "main"
Cohesion: 0.09
Nodes (17): open_camera(), open_camera_checked(), worker(), os_log(), OSController, camera_source_from_env(), format_camera_source(), is_network_source() (+9 more)

### Community 11 - "SystemActionType"
Cohesion: 0.35
Nodes (19): ControlGate, GateState, VoiceCommand, Action, test_controls_locked_drops_system_actions(), test_disarmed_route_drops_system_actions(), test_launcher_mode_still_forwards_right_hand_mouse(), test_launcher_mode_transfers_pointer_to_left_hand() (+11 more)

### Community 15 - "app.py"
Cohesion: 0.07
Nodes (23): apply_voice_commands(), _bar(), draw_cursor_indicator(), draw_roi(), draw_skeleton(), draw_top_bar(), FloatingHUD, get_state() (+15 more)

## Knowledge Gaps
- **1 isolated node(s):** `mouse-controller`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 99 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **8 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `main()` connect `app.py` to `GestureEngine`, `HandObservation`, `two_hand_gestures.py`, `SystemActionType`, `voice_commands.py`, `main`, `SystemActionType`?**
  _High betweenness centrality (0.112) - this node is a cross-community bridge._
- **Are the 29 inferred relationships involving `main()` (e.g. with `.running()` and `.send()`) actually correct?**
  _`main()` has 29 INFERRED edges - model-reasoned connections that need verification._
- **What connects `mouse-controller` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `OneEuroFilter` be split into smaller, more focused modules?**
  _Cohesion score 0.0613107822410148 - nodes in this community are weakly interconnected._
- **Why does `OneEuroFilter` connect `OneEuroFilter` to `test_core.py`, `GestureEngine`, `two_hand_gestures.py`?**
  _High betweenness centrality (0.093) - this node is a cross-community bridge._
- **Are the 37 inferred relationships involving `SystemActionType` (e.g. with `ControlGate` and `LinuxSystemRouter`) actually correct?**
  _`SystemActionType` has 37 INFERRED edges - model-reasoned connections that need verification._
- **Should `test_core.py` be split into smaller, more focused modules?**
  _Cohesion score 0.14095744680851063 - nodes in this community are weakly interconnected._