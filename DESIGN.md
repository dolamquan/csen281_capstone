---
name: Far from Help
description: Wildfire risk drawn as map terrain; station plans ride above it as a numbered green course.
colors:
  course: "#1f5a3d"
  course-ink: "#174630"
  course-wash: "#eaf2ec"
  paper: "#ffffff"
  ground: "#f7f5ef"
  ink: "#1c1a17"
  ink-2: "#4f483f"
  ink-3: "#6b6358"
  rule: "#e2ddd1"
  rule-strong: "#c9c2b3"
  risk-0: "#ffffff"
  risk-1: "#fff3c4"
  risk-2: "#ffd24d"
  risk-3: "#e9a23b"
  risk-4: "#b86b2a"
  risk-5: "#6e4520"
  contour: "#8c5a2b"
  marsh: "#3c8dcb"
  type-remote: "#a0ae5c"
  type-forest: "#8c5a2b"
  type-private: "#f2c230"
  type-tribal: "#3c8dcb"
  type-served: "#c9c4b8"
  good: "#2f7d4f"
  warn: "#a8551b"
typography:
  display:
    fontFamily: "Overpass, system-ui, sans-serif"
    fontSize: "44px"
    fontWeight: 800
    lineHeight: 1.08
    letterSpacing: "-0.025em"
    fontFeature: "tnum"
  lead-figure:
    fontFamily: "Overpass, system-ui, sans-serif"
    fontSize: "46px"
    fontWeight: 800
    lineHeight: 1
    letterSpacing: "-0.025em"
    fontFeature: "tnum"
  headline:
    fontFamily: "Overpass, system-ui, sans-serif"
    fontSize: "31px"
    fontWeight: 800
    lineHeight: 1.12
    letterSpacing: "-0.02em"
    fontFeature: "tnum"
  title:
    fontFamily: "Overpass, system-ui, sans-serif"
    fontSize: "16.5px"
    fontWeight: 700
    letterSpacing: "-0.005em"
    fontFeature: "tnum"
  body:
    fontFamily: "Overpass, system-ui, sans-serif"
    fontSize: "15px"
    fontWeight: 400
    lineHeight: 1.5
    fontFeature: "tnum"
  label:
    fontFamily: "Overpass, system-ui, sans-serif"
    fontSize: "12.5px"
    fontWeight: 600
    lineHeight: 1.35
    fontFeature: "tnum"
  column-head:
    fontFamily: "Overpass, system-ui, sans-serif"
    fontSize: "11.5px"
    fontWeight: 600
    letterSpacing: "0.04em"
    fontFeature: "tnum"
rounded:
  hair: "2px"
  r: "6px"
  pill: "999px"
spacing:
  xs: "6px"
  sm: "10px"
  md: "14px"
  lg: "18px"
  xl: "24px"
  rail: "212px"
  panel: "420px"
components:
  button-primary:
    backgroundColor: "{colors.course}"
    textColor: "{colors.paper}"
    rounded: "{rounded.r}"
    padding: "8px 16px"
    height: "40px"
  button-primary-hover:
    backgroundColor: "{colors.course-ink}"
  button-secondary:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.course-ink}"
    rounded: "{rounded.r}"
    padding: "8px 16px"
    height: "40px"
  button-secondary-hover:
    backgroundColor: "{colors.course-wash}"
  button-quiet:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.r}"
    padding: "8px 16px"
    height: "40px"
  input:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.r}"
    padding: "8px 10px"
    height: "40px"
  chip:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink-2}"
    rounded: "{rounded.pill}"
    padding: "5px 11px"
    height: "32px"
  chip-selected:
    backgroundColor: "{colors.course-wash}"
    textColor: "{colors.course-ink}"
  nav-item-current:
    backgroundColor: "{colors.course-wash}"
    textColor: "{colors.course-ink}"
    rounded: "{rounded.r}"
    padding: "8px 12px"
    height: "44px"
  control-circle:
    textColor: "{colors.course-ink}"
    size: "28px"
  sheet:
    backgroundColor: "{colors.paper}"
    rounded: "{rounded.r}"
    padding: "20px 22px"
---

<!-- Direction seed: 195f9f42 (form "Course over Terrain"; surface brief .impeccable/surfaces/web-index-html.md). Finish review disposition: ship. Recorded from the shipped build in web/src. -->

# Design System: Far from Help

## Overview

**Creative North Star: "Course over Terrain"**

The app is an orienteering map. Model risk is printed as fixed map-ink terrain on the 25 km grid: white runnable ground deepening through open-land yellow to contour brown. Anything that is a decision (a proposed station, a plan, a selection, the primary action) is overprinted above it in one Forest Service green, as a course is overprinted on a printed map: numbered control circles, dashed 8 km rings, start triangles, legs joining nearby sites in build order, and a control-description table in the side panel. The map is the product; panels explain it.

Density is that of a working tool: a white rail on the left with a hairline, a full-height map, and a white 420px panel of ruled sections. Each screen carries one lead figure and a sentence, never a strip of KPI tiles. Surfaces are flat and separated by hairline rules; a faint brown contour texture (the shipped `contours.svg`, 7-12% opacity) sits behind headers and the rail foot as paper grain.

The user rejected purple as the accent and Antonio + Public Sans as the type pairing ("AI generated"). Both decisions are binding: Overpass (Highway Gothic lineage) is the only family, and the accent is Forest Service green.

**Key Characteristics:**
- Risk is terrain in map inks; plans and selections are a green course drawn above it.
- One family, Overpass, sentence-case 800 headings, tabular figures everywhere.
- White paper, hairline rules, no shadows on panels.
- One lead figure plus a sentence per screen; no KPI strips.
- Station states are line states: solid built, dashed proposed, struck removed.

## Colors

Map inks on white paper, with a single overprint green reserved for decisions.

### Primary
- **Forest Service Green** (course): the overprint. Primary buttons, selected segmented options, focus outline, selection highlight, every course mark on the map (legs, dashed rings, control circles, numbers, start triangles), the selected fire's stroke, and the model series in charts. User-pinned.
- **Deep Course Ink** (course-ink): green as text and pressed states. Hover on primary buttons, links, lead figures, flagged risk values, current-nav label.
- **Course Wash** (course-wash): the pale green ground for current nav item, selected list rows, selected chips, table-row hover and the "stations pay" chart band.

### Secondary: the terrain ramp
- **Runnable White to Contour Brown** (risk-0 through risk-5): the calibrated risk ramp, stops at 0, 0.02, 0.05, 0.10, 0.20, 0.35. The same stops (`RISK_STOPS`) colour the map cells, fire dots and the panel risk bars. Upward model contributions use risk-4.
- **Contour Brown** (contour): the grid lines on the map (18% opacity) and the contour texture.
- **Marsh Blue** (marsh): the one cool ink; downward (risk-lowering) contributions and the Tribal-lands type.

### Tertiary: under-served cell types (ISOM inks)
- **Thicket Olive** (type-remote), **Contour Brown** (type-forest), **Open Yellow** (type-private), **Marsh Blue** (type-tribal), **Served Grey** (type-served). Used only on the Under-served screen, its swatches and type dots.

### Neutral
- **Paper** (paper): panels, rail, sheets, map background.
- **Ground** (ground): the page behind document screens, hover fill, empty bar track.
- **Ink** (ink): text, existing stations (black building squares), country lines, table head rules, the dark map hint.
- **Ink 2 / Ink 3** (ink-2, ink-3): secondary text and ledes; meta, ranks, column heads, struck rows.
- **Rule / Rule Strong** (rule, rule-strong): hairline section dividers; control borders, axes and scrollbars.
- **Good / Warn** (good, warn): status text; warn carries error states.

### Named Rules
**The Overprint Rule.** Green means a decision: a plan, a selection, or the primary action. Risk, data and existing infrastructure never take green.

**The Same Ramp Rule.** The risk ramp is one ramp: map cells, fire dots and panel risk bars all read `RISK_STOPS`. Never introduce a second risk scale.

## Typography

**Display Font:** Overpass (with system-ui, sans-serif)
**Body Font:** Overpass (with system-ui, sans-serif)

**Character:** Highway Gothic lineage, the signage face of US roads and federal land; plain, legible at a distance, unmistakably public-service. Weights 400, 600, 700 and 800 are loaded.

### Hierarchy
- **Display** (800, 44px, 1.08, -0.025em; 40px under 820px): document-page titles (Model health).
- **Lead figure** (800, 46px, 1, -0.025em): the one number a screen leads with, in course-ink (ink when the value is not flagged). Metric and figure numbers step down to 34px and 30px.
- **Headline** (800, 31px, 1.12, -0.02em): panel header titles, sentence case.
- **Title** (700, 16.5px): panel section heads; sheet heads 18px.
- **Body** (400, 15px, 1.5): text; ledes 14px in ink-2 capped at 46ch, document ledes 16px at 70ch.
- **Label** (600, 12.5-13.5px): meta lines, fields, chips, segmented options, legends.
- **Column head** (600, 11.5px, 0.04em, uppercase): table column headers only, above a 1.5px ink rule, as on a control-description sheet.

### Named Rules
**The One Family Rule.** Overpass sets everything: headings, figures, labels, chart text. No second display face.

**The Tabular Figure Rule.** `font-variant-numeric: tabular-nums` is set on the body; every figure aligns in columns.

**The Sentence Case Rule.** Headings are sentence case at weight 800. Uppercase is reserved for table column heads.

## Layout

A three-column shell: rail (212px), map (fluid), panel (420px). Document screens (Model health) hide the map and centre a 1120px column with 34px/40px padding, a 28px vertical gap and an auto-fit grid of sheets (min 320px).

Panels are stacks of full-width ruled sections: header at 22px/24px, sections at 18px/24px, each closed by a 1px rule. List rows run edge to edge at 24px side padding. Spacing steps observed: 6, 10, 14, 18, 24px.

Responsive: at 1180px the rail collapses to 76px icons only and the panel narrows to 380px. At 820px the rail becomes a horizontal icon-and-label strip, the map takes 56vh on top and the panel flows below it.

## Elevation & Depth

Flat. Panels, sheets, rail and legends carry no shadow; depth is conveyed by hairline rules, the Ground/Paper tonal step and the green wash for selection. The single shadow in the build is on MapLibre popups, which float over the map. Map controls have their default shadow removed and take a hairline border instead.

### Shadow Vocabulary
- **Map popup** (`box-shadow: 0 6px 20px rgba(28, 26, 23, 0.16)`): transient popups over the map only.

### Named Rules
**The Hairline Rule.** Separate with a 1px rule (or 1.5px ink under table heads), never with a shadow or a filled card.

## Shapes

Gently softened rectangles (6px) on every control, sheet, legend and popup; 2-3px on bars, swatches and type dots; full pills on chips, outcome tags, the map hint and status badge. Circles belong to the map vocabulary: control circles (28px, 2px course stroke), fire dots, and the large-fire outcome ring. Station state is drawn in line style: solid stroke for built, dashed for proposed, line-through for removed.

## Components

### Buttons
Tactile but plain; signage weight.
- **Shape:** softened rectangle (6px), min height 40px, 1.5px border.
- **Primary:** course fill, white 700 14.5px text, 8px 16px. Hover deepens to course-ink; active nudges down 1px. One primary per panel ("Why this risk").
- **Secondary:** white with course-ink text and course border; hover course-wash.
- **Quiet:** transparent, rule-strong border, ink text; hover ground.
- **Icon button:** 40px square, rule-strong border.
- **Disabled:** 45% opacity.

### Segmented control
Joined options in a 6px rule-strong frame, 38px tall, hairline dividers; the pressed option fills course with white text.

### Chips
- **Style:** pill, white, rule-strong border, 600 12.5px ink-2 text, 32px min height.
- **State:** hover takes a course border; pressed takes course-wash fill, course border, course-ink text.

### Cards / Containers
- **Sheet:** paper, 1px rule border, 6px radius, 20px 22px padding, no shadow. Used on document pages.
- **Callout:** ground fill, rule border, 6px; the "wrong tool" variant turns pale yellow so the place where a station is the wrong answer reads as clearly as where it pays.

### Inputs / Fields
- **Style:** white, rule-strong 1px border, 6px, 40px min height; field labels 600 13px ink-2 above.
- **Focus:** border turns course with a course-wash outline. Checkboxes and ranges take course as accent colour.

### Navigation
White rail with a right hairline and contour texture at the foot. Items 44px tall, 600 15px, 20px lucide stroke icons, a screen number on the right. Hover fills ground; current takes course-wash, course-ink text and a pale green inset hairline. Collapses as described in Layout.

### Ranked fire list (signature)
Rows of rank, name, risk value (800 19px, course-ink when flagged) and a 6px risk bar coloured from the terrain ramp with an ink tick at the threshold. Selecting one gives it course-wash and dims the others to 62%; on the map the selected fire gets a 3.5px course stroke and the rest drop to 35%.

### Course and control-description table (signature)
On the map: white-cased course legs (2px), dashed 8 km rings, control circles with white halo numbers, open start triangles, all in course. In the panel: a table led by numbered control circles (dashed when proposed, struck rows when removed), uppercase 11.5px column heads over a 1.5px ink rule, course-wash on row hover.

### Charts
Hand-drawn SVG: hairline grid and axis in rule tones, 11px ink-3 labels, the model series in course at 2.5px, baselines in ink (dashed for "today"), comparators in the map inks, direct end labels instead of legends, and a course-wash band for the range where stations pay.

## Do's and Don'ts

### Do:
- **Do** reserve Forest Service green (course, course-ink, course-wash) for plans, selection and primary actions.
- **Do** draw risk with the shared terrain ramp, white through contour brown, on map and panel alike.
- **Do** draw existing stations as black building squares and proposed stations as dashed green control circles.
- **Do** set everything in Overpass with tabular figures; headings sentence case at 800.
- **Do** lead each screen with one figure and a sentence.
- **Do** separate surfaces with hairline rules on white paper.

### Don't:
- **Don't** use purple, or any second accent hue, for selection or actions (user-rejected).
- **Don't** use Antonio, Public Sans or any second family (user-rejected as "AI generated").
- **Don't** build KPI-tile strips around the map.
- **Don't** put shadows on panels, sheets, rail or legends; popups over the map are the only exception.
- **Don't** colour risk, data or existing infrastructure in green.
