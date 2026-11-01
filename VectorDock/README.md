# VectorDock

VectorDock is an adult-mosquito and egg-monitoring prototype for EpiKD.
The phone-first version uses manual traps, QR identification and phone photos.
The capture app uploads a confirmed photo and requests a Modal counting job.
The repository also contains fixed-camera reference drawings; the forecast model
has not been retrained to use trap measurements.

## Design files

- [Capture app and assistant handoff](capture/README.md): current workflow, hosted services and local checks.
- [Local QR label maker](qr-labels/README.md): create and print container labels.
- [Phone capture specification](PHONE_CAPTURE_SPEC.md): current workflow, QR/sample IDs, storage, job processing, review and acceptance checks.
- [EpiKD integration specification](designs/trap-concept/EpiKD-integration.md): measurement features and forecast-model boundary.
- [Fixed-camera trap drawing viewer](designs/trap-concept/index.html): reference assembly cutaway, side section and top view.
- [Fixed-camera trap drawing — PNG](designs/trap-concept/VectorDock-concept.png).
- [Fixed-camera trap drawing — editable SVG](designs/trap-concept/VectorDock-concept.svg).
- [Fixed-camera integration viewer](designs/trap-concept/EpiKD-integration.html): reference illustration, not the phone capture specification.

![VectorDock fixed-camera reference concept](designs/trap-concept/VectorDock-concept.png)

## Phone-first hardware concept

- A manual trap with a removable, flat adult sticky cassette.
- A separate egg-collection compartment where the physical design supports both channels.
- A waterproof QR label and readable trap ID on the housing.
- A separate sample ID for each card or strip exposure.
- A phone and a repeatable photo setup with diffuse light and a scale marker at service.
- No required onboard camera, power supply or network connection at the trap.

The phone needs connectivity when it uploads. The first version does not promise offline synchronization.
It does not collect continuous temperature or humidity. A separate logger is a later option.

The existing drawings show a fixed-camera concept with a proposed 80 × 60 mm adult surface.
They do not specify the selected phone-first workflow. All dimensions remain provisional.
The drawing is not fabrication-ready CAD.

## Sticky surface: supply constraint

Mosquito-specific replacement cards and the proposed specialist insect adhesive are unavailable to the builder.
The proposed hackathon substitute is a basic fly-catching sticky sheet mounted flat in the cassette.
Use a plain, unbaited, unscented product where available. A yellow sheet is acceptable for the prototype.
No specific locally available product has been selected or validated.

Keep the factory adhesive coating, exposed area, product and color consistent during each measurement series.
Record replacements and product changes. Do not put adhesive on the egg strip.
Mosquito retention, image glare and adhesive behavior in heat and humidity still need tests.

## Connection to EpiKD

The intended first inputs are exposure-normalized adult catch rates, standardized egg rates
and measurement-quality fields. Local air inputs remain unavailable without separate valid measurements.
The design keeps the monthly forecast clock and requires origin-specific feature availability.

Existing models cannot learn new inputs during inference.
A separate `EpiKD-Vector` experiment needs real trap measurements paired with later dengue outcomes.
The existing historical panel contains no VectorDock measurements.
No improvement in forecast accuracy, calibration or outbreak warning is established.

Before field use, validate emergence prevention, servicing, capture performance and counting.
Adult adhesive and screens alone are not a complete emergence-prevention system.

## View fixed-camera reference drawings locally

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
