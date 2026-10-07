---
version: alpha
name: "FAFB Walking Lab"
description: "A dark scientific-instrument console for configuring, observing, and replaying reproducible fruit-fly brain experiments."
colors:
  background: "#07100e"
  surface: "#0e1b18"
  surface-raised: "#10231e"
  border: "rgba(166, 214, 196, 0.16)"
  text: "#e8f2ed"
  muted: "#82968d"
  primary: "#79f0b0"
  primary-strong: "#25b67c"
  sensory: "#6fd4d0"
  danger: "#ff8c70"
  warning: "#e8c168"
typography:
  display:
    fontFamily: "Georgia, 'Times New Roman', serif"
  body:
    fontFamily: "Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
  data:
    fontFamily: "ui-monospace, 'Cascadia Mono', 'Segoe UI Mono', monospace"
rounded:
  sm: "0.25rem"
  md: "0.5rem"
  lg: "0.875rem"
  pill: "999px"
spacing:
  panel-gap: "0.75rem"
  panel-padding: "0.9375rem"
  control-height: "2.625rem"
components:
  button: {}
  field: {}
  panel: {}
  toast: {}
  progress: {}
  region-map: {}
---

# FAFB Walking Lab Design System

## Overview

### Creative North Star

The interface should feel like a compact electrophysiology bench: dark optical surfaces, restrained status illumination, legible traces, and explicit provenance beside every claim. The user requested a 3D arena with an orbitable camera. It displays the pinned FlyGym geometry and measured body poses, with a stable ground grid and separate render and simulation update rates.

### Product context and register

- **Audience and primary job:** researchers and engineers configure a reproducible FAFB experiment, inspect its closed-loop signals, and replay validated remote results.
- **Target market and locale:** local scientific use; English is the maintained interface language.
- **Usage scene:** desktop and small-laptop browsers on a trusted local machine, with dense telemetry and long-running jobs.
- **Register:** product/instrument. Scientific status and failure recovery lead; brand expression stays secondary.
- **Memorable signature:** a stable bilateral neuropil plate that behaves like a specimen atlas, retaining anatomical identity while activity changes.
- **Restraint:** forms, progress, replay controls, and errors use familiar native semantics and quiet geometry.
- **Anti-references:** no generic SaaS analytics cards, neon cyberpunk decoration, biological tissue motion, or game-like threat effects.
- **Token ownership/runtime mapping:** the established CSS variables in `src/flybrain/static/styles.css` remain canonical. This document mirrors their accepted semantic roles; durable token changes update both files together.

## Colors

The near-black green background and layered laboratory surfaces minimize glare. Primary green denotes verified or enabled scientific paths, cyan denotes sensory data, coral denotes errors/threats, and amber denotes caution or unqualified capability. Text or icons always accompany semantic color. The product has one dark theme; forced-colors mode returns control to system colors.

## Typography

Georgia is reserved for the product and panel titles, giving the instrument a specimen-catalog character. Inter/system sans carries controls and explanations. Monospace is reserved for measured values, identifiers, hashes, and timestamps. Uppercase tracking is limited to short instrument labels and never used for paragraphs.

## Layout

The desktop workspace uses a dense multi-column instrument bench. The arena/replay surface remains the visual anchor, experiment controls form the right-hand rail, and evidence panels wrap below. At narrower widths the layout becomes one column without requiring horizontal page scrolling. Async states reserve their height so controls do not jump while jobs advance.

## Elevation & Depth

Hierarchy comes from tonal surfaces, thin borders, and one soft panel shadow. The sticky status bar may blur content beneath it. Data cells, region tiles, and form fields remain flat; glow is reserved for verified/running indicators and never used as ambient decoration.

## Shapes

Panels use the large radius, fields and buttons use the medium radius, compact evidence marks use the small radius, and state chips use a pill. Borders remain thin and low contrast until focus, warning, or error requires emphasis.

## Components

### Foundational visual states

Every control defines default, hover, focus-visible, active, disabled, and busy states. Focus uses a two-part primary ring. Warning and error states pair text with color. Long jobs show named stages and determinate progress only when simulated work is measured; otherwise they show an indeterminate instrument sweep. Reduced motion removes transforms and pulsing.

### Buttons and actions

Primary solid green is reserved for starting an eligible run or replay. Secondary actions use quiet outlines. Stop is neutral because stopping a run is expected and recorded, not destructive. Button dimensions remain stable while busy and duplicate activation is blocked.

### Navigation and data display

The application is a single dashboard. Replay paging uses bounded cursor reads and direct seek rather than an unbounded spike table. Region tiles keep stable bilateral positions and expose numeric activity in text. Canvas views always have adjacent textual status.

Playback controls belong beside the arena. A full-brain recording and a new local CPU experiment have separate named actions. Rendering FPS never substitutes for simulation progress: the arena reports initialization stage, elapsed wall time, completed frames, and captured or saved spike counts. Refreshing an active experiment recovers its controls and measured state. A silent walking pathway is stated explicitly beside its recorded neural activity.

### Forms and overlays

Native selects are intentional: the operating-system popup is acceptable for this local scientific tool. Every field has a visible associated label. The product owns validation messages and uses a single stable live-region toast for transient acknowledgement; persistent failures remain in their panel.

### Iconography

Small text glyphs are acceptable only for familiar reset/playback controls and require accessible names. Scientific labels and actions retain text; icon-only mystery controls are not introduced.

### Motion

Motion communicates running, replay, or state transition. Control feedback is 120–200 ms, interruptible, and disabled under `prefers-reduced-motion`. No continuous decorative motion is used.

### Content and data visualization

Copy names the execution mode and evidence level directly: reduced versus complete, live versus replay, neural-only versus embodied, and proxy versus measurement. Rates use Hz, position uses mm, temperature uses °C, simulation time uses seconds, and FlyWire IDs remain lossless strings in browser data.

## Do's and Don'ts

- **Do:** preserve stable anatomical and execution-mode identity while values change.
- **Do:** explain why an action is unavailable and how a researcher can qualify it.
- **Don't:** imply live control when displaying recorded remote data.
- **Don't:** trade record integrity, accessibility, or scientific labeling for visual drama.
