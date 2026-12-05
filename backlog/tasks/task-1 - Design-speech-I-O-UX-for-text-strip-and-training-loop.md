---
id: TASK-1
title: Design speech I/O UX for text strip and training loop
status: Done
assignee: []
created_date: '2026-03-21T03:03:00Z'
updated_date: '2026-12-05T12:16:31Z'
labels:
  - design
  - stt
  - ux
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Design how speech-to-text input integrates with the display and training loop. The SpeechListener and TextBuffer infrastructure is already implemented; this task covers the UX and control flow decisions that remain before wiring STT into train.py.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Decide how spoken text appears in the text strip (visual distinction between user input and model-generated output, e.g. colour, prefix, separate row)
- [x] #2 Design mode switching: how the system chooses between using transcribed speech as training data augmentation vs inference prompt
- [x] #3 Decide whether STT is always-on or opt-in (e.g. --enable-stt flag, or runtime toggle)
- [x] #4 Design training loop integration: whether speech events interrupt for immediate inference or queue text for training data, and how these interact with snapshot timing
- [x] #5 Document the design decisions in a short design doc or README section
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Closed by audit 2026-12-05: implemented as the MUSE/LISTENING/RESPONDING state machine (b644bdc, src/brainscan/conversation.py): separate audience and model lanes with partial/source-tag styling, committed speech both seeds a response and feeds the training TextBuffer, STT on by default with --no-mic, documented in AGENTS.md's 'Conversation state machine' section.
<!-- SECTION:NOTES:END -->
