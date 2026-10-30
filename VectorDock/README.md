# VectorDock

VectorDock is a proposed adult-mosquito and egg-monitoring station for EpiKD.
This snapshot contains the trap concept and the model integration design.
It does not implement firmware, a measurement pipeline or a retrained forecast model.

## Design files

- [Trap drawing viewer](designs/trap-concept/index.html): assembly cutaway, side section and top view.
- [Trap drawing — PNG](designs/trap-concept/VectorDock-concept.png).
- [Trap drawing — editable SVG](designs/trap-concept/VectorDock-concept.svg).
- [EpiKD integration viewer](designs/trap-concept/EpiKD-integration.html).
- [EpiKD integration specification](designs/trap-concept/EpiKD-integration.md).

![VectorDock trap concept](designs/trap-concept/VectorDock-concept.png)

## Current hardware concept

- One ESP32-CAM with an OV2640 camera for the adult capture surface.
- A removable, flat adult sticky cassette with a proposed 80 × 60 mm active area.
- Brief diffused lighting and a protected camera compartment.
- A shaded, ventilated DHT22 for ambient air temperature and relative humidity.
- A separate egg-collection compartment with manual close-up imaging at service.
- USB power and WiFi for the first bench prototype.

All dimensions are provisional. The drawing is not fabrication-ready CAD.

## Sticky surface: supply constraint

Mosquito-specific replacement cards and the proposed specialist insect adhesive are unavailable to the builder.
The proposed hackathon substitute is a basic fly-catching sticky sheet mounted flat in the cassette.
Use a plain, unbaited, unscented product where available. A yellow sheet is acceptable for the prototype.
No specific locally available product has been selected or validated.

Keep the factory adhesive coating, exposed area, product and color consistent during each measurement series.
Record replacements and product changes. Do not put adhesive on the egg strip.
Mosquito retention, image glare and adhesive behavior in heat and humidity still need tests.

## Connection to EpiKD

The intended inputs are exposure-normalized adult catch rates, standardized egg rates,
local air measurements and measurement-quality fields.
The design keeps the monthly forecast clock and requires origin-specific feature availability.

Existing models cannot learn new inputs during inference.
A separate `EpiKD-Vector` experiment needs real trap measurements paired with later dengue outcomes.
The existing historical panel contains no VectorDock measurements.
No improvement in forecast accuracy, calibration or outbreak warning is established.

Before field use, validate emergence prevention, servicing, capture performance and counting.
Adult adhesive and screens alone are not a complete emergence-prevention system.

## View locally

GitHub displays the PNG, SVG and Markdown files. It does not run the HTML viewers as an app.
From the EpiKD repository root, serve the design folder:

```bash
python -m http.server 4311 --directory VectorDock/designs
```

Open `http://localhost:4311/trap-concept/index.html`.
The viewers use local assets and do not require a model API connection.

Regenerate the trap SVG and HTML from the repository root with:

```bash
python VectorDock/designs/trap-concept/draw_design.py
```

The generator does not regenerate the PNG. Use the drawing viewer's **Download PNG** control for that export.
