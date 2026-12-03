# Graph Report - Mouse controller  (2026-11-30)

## Corpus Check
- 20 files · ~20,507 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 2 file(s) not represented in the graph (top: (none) 1, .command 1)

## Summary
- 437 nodes · 1415 edges · 16 communities (10 shown, 6 thin omitted)
- Extraction: 78% EXTRACTED · 22% INFERRED · 0% AMBIGUOUS · INFERRED: 314 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `39706ca0`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- OneEuroFilter
- test_core.py
- GestureEngine
- HandObservation
- two_hand_gestures.py
- SystemActionType
- install_voice_daemon.sh
- voice_commands.py
- main
- SystemActionType
- app.py

## God Nodes (most connected - your core abstractions)
1. `TwoHandGestureEngine` - 54 edges
2. `main()` - 50 edges
3. `SystemActionType` - 45 edges
4. `AssignedHands` - 39 edges
5. `LinuxSystemRouter` - 36 edges
6. `SystemAction` - 34 edges
7. `Driver` - 33 edges
8. `GestureEngine` - 33 edges
9. `_pose_obs()` - 25 edges
10. `ActionType` - 25 edges

## Surprising Connections (you probably didn't know these)
- `test_left_ok_emits_toggle_launcher()` --uses--> `SystemActionType`  [INFERRED]
  tests/test_two_hand_gestures.py → two_hand_gestures.py
- `test_left_peace_emits_toggle_volume_unlock()` --uses--> `SystemActionType`  [INFERRED]
  tests/test_two_hand_gestures.py → two_hand_gestures.py
- `test_left_shaka_emits_lock_all_controls()` --uses--> `SystemActionType`  [INFERRED]
  tests/test_two_hand_gestures.py → two_hand_gestures.py
- `test_open_left_hand_does_not_open_overview()` --uses--> `SystemActionType`  [INFERRED]
  tests/test_two_hand_gestures.py → two_hand_gestures.py
- `test_ok_palm_move_switches_gnome_workspace()` --uses--> `SystemActionType`  [INFERRED]
  tests/test_two_hand_gestures.py → two_hand_gestures.py

## Import Cycles
- None detected.

## Communities (16 total, 6 thin omitted)

### Community 0 - "OneEuroFilter"
Cohesion: 0.07
Nodes (16): LowPassFilter, OneEuroFilter, Air Mouse · Gesture HCI, Files, Gestures, Knowing where your hand is while using other apps, Linux, macOS (+8 more)

### Community 1 - "test_core.py"
Cohesion: 0.09
Nodes (43): smoothing_factor(), ActionType, _dist(), extract_features(), FingerStateDetector, FSMState, GestureEvent, normalized_distance() (+35 more)

### Community 2 - "GestureEngine"
Cohesion: 0.11
Nodes (6): GestureConfig, GestureEngine, test_roi_follows_hand_origin(), test_roi_mapping_corners(), test_roi_sits_bottom_center(), test_update_config_propagates_to_filters()

### Community 4 - "HandObservation"
Cohesion: 0.19
Nodes (12): HandTracker, _centroid(), HandObservation, _near(), _relabel(), RoleAssigner, selfie_hand_label(), _hand() (+4 more)

### Community 6 - "two_hand_gestures.py"
Cohesion: 0.15
Nodes (40): HandFeatures, AssignedHands, _crossed_index_obs(), _obs(), _pose_obs(), test_both_index_fingers_forming_x_closes_tab(), test_index_thumb_pinch_drag_only_after_hold(), test_landmark_fist_emits_no_move() (+32 more)

### Community 7 - "SystemActionType"
Cohesion: 0.17
Nodes (14): LinuxSystemRouter, test_adopt_gate_baseline_before_set_volume(), test_app_switch_holds_super_and_taps_tab(), test_close_tab_uses_ctrl_w(), test_current_volume_parses_pactl_percent(), test_gnome_workspace_uses_super_page(), test_launcher_toggle_prefers_uinput_when_available(), test_launcher_toggle_uses_super_key() (+6 more)

### Community 9 - "voice_commands.py"
Cohesion: 0.07
Nodes (23): ensure_hand_model(), mic_banner(), prepare_linux_display(), _xauth_mit_cookie(), Current demo limitations, Two-Hand v1, test_listener_poll_drains_events(), test_parse_rejects_low_confidence_text() (+15 more)

### Community 10 - "main"
Cohesion: 0.20
Nodes (3): os_log(), OSController, main()

### Community 11 - "SystemActionType"
Cohesion: 0.33
Nodes (19): ControlGate, GateState, VoiceCommand, Action, test_controls_locked_drops_system_actions(), test_disarmed_route_drops_system_actions(), test_launcher_mode_still_forwards_right_hand_mouse(), test_launcher_mode_transfers_pointer_to_left_hand() (+11 more)

### Community 15 - "app.py"
Cohesion: 0.06
Nodes (26): apply_voice_commands(), _bar(), draw_cursor_indicator(), draw_roi(), draw_skeleton(), draw_top_bar(), FloatingHUD, get_state() (+18 more)

## Knowledge Gaps
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `main()` connect `app.py` to `GestureEngine`, `HandObservation`, `two_hand_gestures.py`, `SystemActionType`, `voice_commands.py`, `main`, `SystemActionType`?**
  _High betweenness centrality (0.124) - this node is a cross-community bridge._
- **Are the 31 inferred relationships involving `main()` (e.g. with `.running()` and `.send()`) actually correct?**
  _`main()` has 31 INFERRED edges - model-reasoned connections that need verification._
- **Should `OneEuroFilter` be split into smaller, more focused modules?**
  _Cohesion score 0.07396870554765292 - nodes in this community are weakly interconnected._
- **Why does `GestureEngine` connect `GestureEngine` to `test_core.py`, `two_hand_gestures.py`, `app.py`?**
  _High betweenness centrality (0.096) - this node is a cross-community bridge._
- **Are the 37 inferred relationships involving `SystemActionType` (e.g. with `ControlGate` and `LinuxSystemRouter`) actually correct?**
  _`SystemActionType` has 37 INFERRED edges - model-reasoned connections that need verification._
- **Should `test_core.py` be split into smaller, more focused modules?**
  _Cohesion score 0.091324200913242 - nodes in this community are weakly interconnected._
- **Why does `OneEuroFilter` connect `OneEuroFilter` to `test_core.py`, `GestureEngine`?**
  _High betweenness centrality (0.088) - this node is a cross-community bridge._