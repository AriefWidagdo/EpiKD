"""Generate the editable VectorDock concept sheet and its offline HTML viewer.
All dimensions are proposed packaging targets, not fabrication dimensions.
"""
from pathlib import Path
from html import escape
import math

OUT = Path(__file__).resolve().parent
INK = '#1c343a'
MUTED = '#607277'
LINE = '#cfdbd8'
PAPER = '#f7f6ef'
TEAL = '#087d78'
GOLD = '#a46a22'
SVG = []


def add(s):
    SVG.append(s)


def rect(x, y, w, h, fill='none', stroke='none', rx=0, extra=''):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" {extra}/>')


def path(d, stroke=INK, fill='none', width=1.5, extra=''):
    add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round" {extra}/>')


def line(x1, y1, x2, y2, stroke=INK, width=1.5, extra=''):
    path(f'M{x1},{y1} L{x2},{y2}', stroke, width=width, extra=extra)


def text(x, y, s, size=18, color=INK, weight=400, extra=''):
    add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" {extra}>{escape(s)}</text>')


def lines(x, y, rows, size=18, color=MUTED, leading=26):
    for i, row in enumerate(rows):
        text(x, y+i*leading, row, size, color)


def poly(points, fill, stroke=INK, width=1.3, extra=''):
    coords = ' '.join(f'{x:.1f},{y:.1f}' for x, y in points)
    add(f'<polygon points="{coords}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" stroke-linejoin="round" {extra}/>')


def circle(x, y, r, fill='none', stroke=INK, width=1.5):
    add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')


def badge(x, y, n, color=TEAL):
    circle(x, y, 17, PAPER, color, 2)
    text(x, y+6, str(n).zfill(2), 16, color, 700, 'text-anchor="middle"')


def leader(points, n, color=TEAL):
    path('M'+' L'.join(f'{x:.1f},{y:.1f}' for x,y in points), color, width=1.4)
    circle(*points[0], 3, color, color)
    badge(*points[-1], n, color)


def panel(x, y, w, h, n, title, subtitle):
    rect(x, y, w, h, '#ffffff', LINE)
    text(x+24, y+36, n, 14, TEAL, 700, 'letter-spacing="2"')
    text(x+65, y+37, title, 22, INK, 600)
    text(x+24, y+66, subtitle, 15, MUTED)


def P(x, y, z):
    return (575 + 1.65*(x-y), 675 + .72*(x+y) - 1.65*z)


def face(vertices, color, stroke=INK, extra=''):
    poly([P(*v) for v in vertices], color, stroke, extra=extra)


def box(x, y, z, w, d, h, top='#e1e7e4', front='#9aa9a7', side='#b6c4c1', extra=''):
    face([(x,y+d,z),(x+w,y+d,z),(x+w,y+d,z+h),(x,y+d,z+h)], front, extra=extra)
    face([(x+w,y,z),(x+w,y+d,z),(x+w,y+d,z+h),(x+w,y,z+h)], side, extra=extra)
    face([(x,y,z+h),(x+w,y,z+h),(x+w,y+d,z+h),(x,y+d,z+h)], top, extra=extra)


def iso_line(a, b, color=INK, width=1.5, extra=''):
    line(*P(*a), *P(*b), color, width, extra)


def iso_ring(cx, cy, z, r, fill, stroke=INK):
    pts = [P(cx+r*math.cos(t), cy+r*math.sin(t), z) for t in [i*math.tau/64 for i in range(64)]]
    poly(pts, fill, stroke)


def iso_cylinder(cx, cy, z, r, h, fill, top):
    # Visible half of an upright cylinder. This is a concept illustration.
    ts = [i*math.pi/32 for i in range(33)]
    front = [P(cx+r*math.cos(t), cy+r*math.sin(t), z+h) for t in ts]
    front += [P(cx+r*math.cos(t), cy+r*math.sin(t), z) for t in reversed(ts)]
    poly(front, fill)
    iso_ring(cx, cy, z+h, r, top)


def dim(x1, y1, x2, y2, label, tx, ty, rotate=None):
    line(x1,y1,x2,y2,MUTED,1, 'marker-start="url(#dim)" marker-end="url(#dim)"')
    extra = 'text-anchor="middle"'
    if rotate is not None:
        extra += f' transform="rotate({rotate} {tx} {ty})"'
    text(tx,ty,label,14,MUTED,500,extra)


add('<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="1500" viewBox="0 0 1800 1500" role="img" aria-labelledby="title desc">')
add('<title id="title">VectorDock — adult mosquito and egg monitoring station, concept revision A</title>')
add('<desc id="desc">Labelled isometric cutaway, side section and top view. One ESP32-CAM views a flat adult sticky cassette. A separate egg pod uses manual imaging. All dimensions are provisional.</desc>')
add('''<defs>
  <pattern id="mesh" width="8" height="8" patternUnits="userSpaceOnUse"><path d="M0 0H8 M0 0V8" fill="none" stroke="#648784" stroke-width=".65"/></pattern>
  <pattern id="section" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0V9" stroke="#9caaa5" stroke-width="2"/></pattern>
  <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#087d78"/></marker>
  <marker id="dim" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto-start-reverse"><path d="M6,0 L0,3 L6,6" fill="none" stroke="#607277" stroke-width="1"/></marker>
</defs>''')
add('<g font-family="Segoe UI, DejaVu Sans, sans-serif">')
rect(0,0,1800,1500,PAPER)
text(40,48,'EPIKD / FIELD INSTRUMENTS',16,TEAL,700,'letter-spacing="3"')
text(40,105,'VectorDock',57,INK,600,'font-family="Georgia, serif"')
text(465,104,'Adult capture. Egg sampling. Local climate.',21,MUTED)
rect(1355,35,405,72,'#e7eeea',LINE)
text(1375,64,'CONCEPT A · HACKATHON PROTOTYPE',15,TEAL,700)
text(1375,88,'Proposed geometry — not fabrication-ready',14,MUTED)

panel(40,140,1060,790,'01','Assembly / optical cutaway','Front and right walls are transparent. Roof is lifted 30 mm for visibility.')
panel(1120,140,640,790,'02','Parts & purpose','One camera for adults. Egg images are a separate workflow.')
panel(40,950,1060,395,'03','Side section · A—A','Proposed packaging only. Set the final optical distance with a focus test.')
panel(1120,950,640,395,'04','Top view / sampling boundary','The two modules use separate reservoirs and collection surfaces.')

# Main assembly: geometry in nominal millimetres, z up.
# Base and back/left enclosure walls.
add('<g id="assembly" transform="translate(55 35) scale(.9)">')
box(-5,-5,0,190,190,10,'#dce4df','#9dada8','#b3c1bb')
face([(0,0,10),(180,0,10),(180,0,225),(0,0,225)],'#dee6e2')
face([(0,0,10),(0,180,10),(0,180,225),(0,0,225)],'#c6d2cb')
# Back wall ribs and cassette rails.
for x in (12,168):
    box(x,4,100,5,10,105,'#9aaea4','#8c9f94','#a4b4aa')
box(44,15,113,92,5,74,'#334b4e','#334b4e','#53686a')
face([(50,21,120),(130,21,120),(130,21,180),(50,21,180)], '#f0dfab',GOLD)
# Card scale markings and illustrative static insects.
for x in range(56,127,8):
    iso_line((x,21.5,123),(x,21.5,126),GOLD,.8)
for x,z in [(66,153),(101,161),(114,139)]:
    iso_line((x-1.2,22,z-3),(x+1.2,22,z+3),INK,2)
    for dz in (-2,0,2):
        iso_line((x,22,z+dz),(x-4,22,z+dz-2),INK,.8)
        iso_line((x,22,z+dz),(x+4,22,z+dz+2),INK,.8)
# Reservoir: walls shown translucent; no volume or dosing is specified.
box(14,14,15,152,152,65,'#c1d8d0','#adc9bf','#bed6ce')
face([(18,18,55),(162,18,55),(162,162,55),(18,162,55)],'#72b5ac',TEAL)
face([(18,162,19),(162,162,19),(162,162,55),(18,162,55)],'#a3d0c3',TEAL)
face([(162,18,19),(162,162,19),(162,162,55),(162,18,55)],'#b5d8cc',TEAL)
# Screen over the lure cup, not a complete adult-emergence safety system.
face([(12,12,86),(168,12,86),(168,168,86),(12,168,86)],'#d7e6de')
face([(12,12,86.5),(168,12,86.5),(168,168,86.5),(12,168,86.5)],'url(#mesh)',TEAL)
# Cup pull tab.
box(75,168,37,30,14,12,'#dce5dc','#9eb8a7','#bed0bc')
# Optical field; behind the front pod and clear of the screen.
face([(90,177,155),(50,21,120),(130,21,120)],'#d5eee6','none',extra='opacity=".55"')
face([(90,177,155),(50,21,180),(130,21,180)],'#d5eee6','none',extra='opacity=".55"')
for q in [(50,21,120),(130,21,120),(50,21,180),(130,21,180)]:
    iso_line((90,177,155),q,TEAL,1, 'stroke-dasharray="5 5"')
# Ghost front and right shell: vents remain on real side walls, not on the window.
face([(0,180,10),(180,180,10),(180,180,225),(0,180,225)],'#d8e4de',MUTED,extra='fill-opacity=".16" stroke-dasharray="6 5"')
face([(180,0,10),(180,180,10),(180,180,225),(180,0,225)],'#d8e4de',MUTED,extra='fill-opacity=".1" stroke-dasharray="6 5"')
# Side entry slit and its outer rain eyebrow.
face([(180,62,176),(180,123,176),(180,123,194),(180,62,194)],'#34494a')
box(180,56,196,9,74,5,'#5a706c','#344b48','#47605a')
# Transparent optical window on front wall.
face([(63,180.5,132),(117,180.5,132),(117,180.5,181),(63,180.5,181)],'#d9f2ed',TEAL,extra='fill-opacity=".55"')
# Dry front camera pod, shown cut open to reveal board/lens.
box(52,184,122,76,35,69,'#9bac9d','#d1dad1','#9bad9e',extra='fill-opacity=".82"')
face([(58,187,128),(121,187,128),(121,187,183),(58,187,183)],'#385650')
for x in (63,115):
    iso_line((x,188,133),(x,188,177),'#b9cbb5',2)
# Camera lens oriented toward the rear panel; octagon drawn on the board plane.
lenspts = [(90+10*math.cos(i*math.tau/16),188.5,155+10*math.sin(i*math.tau/16)) for i in range(16)]
face(lenspts,'#233c3b')
face([(90+5*math.cos(i*math.tau/16),189,155+5*math.sin(i*math.tau/16)) for i in range(16)],'#76a9a0')
# Diffused LED bars, beside viewing window; not an insect lure.
for x in (55,122):
    box(x,177,139,4,3,36,'#f5e5bb','#f5e5bb','#dec98f')
# Cable routed outside wet volume to the lift-off hood.
iso_line((112,205,184),(112,205,228),INK,2.5)
# USB cable routed outward, no circuit pin assignment claimed.
path('M'+' L'.join(f'{a:.1f},{b:.1f}' for a,b in [P(128,210,140),P(150,234,140),P(170,250,114)]),INK,width=3)
# Lifted smart roof with four alignment posts.
for x,y in [(7,7),(173,7),(7,173),(173,173)]:
    iso_line((x,y,225),(x,y,255),MUTED,1,'stroke-dasharray="4 5"')
box(-15,-15,255,210,245,15,'#304d4b','#223d3c','#3e5e58')
# DHT22: separate white louvred shield, off the main wet cavity.
box(-63,65,180,38,48,46,'#ecede1','#e0e5d8','#cfd9cc')
for z in range(185,221,7):
    iso_line((-62,114,z),(-27,114,z),'#71887b',1.1)
box(-69,60,228,50,60,5,'#faf7e8','#d5dfd1','#e6e9d9')
iso_line((-24,88,207),(0,88,207),INK,2)
# Separate egg sidecar on its own foot.
iso_cylinder(266,90,0,45,10,'#adb9aa','#cdd5c4')
iso_cylinder(266,90,10,41,88,'#6a7865','#bac8ac')
iso_ring(266,90,99,36,'#97bcb0',TEAL)
# Egg strip crosses the waterline and is accessible from above.
face([(248,85,45),(269,85,45),(269,85,130),(248,85,130)],'#d4be83',GOLD)
for z in (93,104,116):
    iso_line((253,85.5,z),(255,85.5,z+1),INK,1.7)
# Sidecar rain hood, lifted to show strip, and entry clearance.
for x,y in [(237,75),(289,107)]:
    iso_line((x,y,98),(x,y,147),'#586d58',2)
iso_cylinder(266,90,148,49,5,'#50644f','#72866a')
# Fixed base link: modules remain hydraulically separate.
box(181,75,0,41,20,6,'#b7c4b4','#93a78f','#a9bba2')
add('</g>')

# Leaders are outside major components and share the legend numbering.
add('<g class="annotations" transform="translate(55 35) scale(.9)">')
leader([P(110,15,268),(790,264),(1007,264)],1)
leader([P(92,217,156),(330,527),(177,527)],2)
leader([P(130,21,179),(872,417),(1007,417)],3)
leader([P(188,91,192),(878,528),(1007,528)],4)
leader([P(110,162,55),(427,827),(177,827)],5)
leader([P(-45,112,205),(251,361),(177,361)],6)
leader([P(267,88,129),(932,699),(1007,699)],7,GOLD)
text(71,900,'Main body target: 180 W × 180 D × 240 H mm',15,MUTED)
text(71,920,'Accessories extend beyond this footprint. Illustration is not to scale.',13,MUTED)
add('</g>')

# Parts key.
parts = [
('Reusable smart roof',['Lift-off rain hood with access to the camera pod.','Gasket and splash protection need bench tests.']),
('Dry ESP32-CAM pod',['OV2640 views the cassette through a clear window.','Diffused LEDs switch on only during capture.']),
('Adult capture cassette',['Proposed active area: 80 × 60 mm. Flat and removable.','Cartridge ID + scale marks support repeat imaging.']),
('Sheltered adult entrances',['Side openings lead into the capture chamber.','Entry size and capture efficiency are not validated.']),
('Removable lure reservoir',['Screened top separates the lure from the camera view.','Immature control is still required before field use.']),
('DHT22 ambient shield',['Ventilated, shaded and outside the wet headspace.','Keep the sensor away from heat from the ESP32.']),
('Separate egg pod',['A rough strip crosses its own waterline.','Manual macro image at service; no second camera.']),
]
for i,(heading,body) in enumerate(parts,1):
    y=255+(i-1)*91
    badge(1161,y-6,i,GOLD if i==7 else TEAL)
    text(1191,y,heading,19,INK,600)
    lines(1191,y+25,body,14,MUTED,21)

# Section A-A. y maps to left-right; camera front at left, card rear at right.
# Main enclosure section dimensions: 180 mm deep x 240 mm high.
sx,sy,ss=208,1295,1.10
Q=lambda depth,z:(sx+depth*ss,sy-z*ss)
# Ground and rear wall.
line(96,1295,1016,1295,LINE,1)
rect(*Q(0,10),198,11,'#b5c5b7',INK)
rect(*Q(176,225),4.4,236.5,'url(#section)',INK)
# Lid, normal assembled position.
rect(*Q(-15,240),269.5,16.5,'#304d4b',INK)
# Lure reservoir.
rect(*Q(14,80),167.2,71.5,'#d2e4d9',TEAL)
rect(*Q(18,55),158.4,39.6,'#8fc6b5','none')
line(*Q(18,55),*Q(162,55),TEAL,1.2)
rect(*Q(12,87),171.6,5.5,'url(#mesh)',TEAL)
# Card at depth 160, camera at depth 4.
rect(*Q(157,180),5.5,66,'#e9d39b',GOLD)
rect(*Q(-35,187),38.5,75.9,'#d8e1d6',INK)
rect(*Q(0,181),3.3,55,'#cce7df',TEAL)
rect(*Q(-14,164),10,19.8,'#35514b',INK)
# Sight cone and axis, not a specified lens focal length.
poly([Q(2,155),Q(157,180),Q(157,120)],'#e0efe5','none')
for z in (120,180):
    line(*Q(2,155),*Q(157,z),TEAL,1,'stroke-dasharray="4 4"')
line(*Q(4,155),*Q(155,155),TEAL,1.5,'marker-end="url(#arrow)"')
# Front wall is cut at the camera window.
line(*Q(0,10),*Q(0,128),INK,2)
line(*Q(0,183),*Q(0,225),INK,2)
# Service arrows: slide cup toward the front; cassette lifts when roof opens.
line(*Q(30,35),*Q(-65,35),TEAL,1.8,'marker-end="url(#arrow)"')
line(*Q(162,183),*Q(162,215),GOLD,1.8,'marker-end="url(#arrow)"')
# Dimensions and section labels.
line(*Q(0,0),128,1295,MUTED,1)
line(*Q(0,240),128,1031,MUTED,1)
dim(128,1295,128,1031,'240 mm',112,1165,-90)
dim(208,1320,406,1320,'180 mm body depth',307,1338)
text(477,1064,'OPTICS FIRST',14,TEAL,700,'letter-spacing="2"')
lines(477,1096,[
    'Camera → clear window → flat adult cassette.',
    'Adjust the mount to test focus and full-card visibility.',
    'Do not select a final lens distance from this drawing.'
],17,INK,26)
text(477,1192,'SERVICE WITHOUT OPEN WATER IN THE CAMERA POD',13,TEAL,700)
lines(477,1220,[
    'Lift roof / change cassette. Slide out reservoir separately.',
    'Screen is not a complete emergence-prevention system.',
    'Egg pod has its own water and its own service record.'
],16,MUTED,25)
text(158,1072,'DRY',12,TEAL,700)
text(267,1235,'WET',14,TEAL,700)

# Top plan. Scale is schematic and explicitly not a fabrication drawing.
px,py,ps=1203,1073,1.03
T=lambda x,y:(px+x*ps,py+y*ps)
rect(*T(0,0),180*ps,180*ps,'#e7ede3',INK)
rect(*T(12,12),156*ps,156*ps,'url(#mesh)',TEAL)
# Rear cassette plane.
rect(*T(50,15),80*ps,7*ps,'#e9d39b',GOLD)
# Camera pod at front.
rect(*T(52,184),76*ps,35*ps,'#cedbcf',INK)
rect(*T(64,178),52*ps,6*ps,'#cce7df',TEAL)
# FOV triangle, within adult chamber only.
poly([T(90,178),T(50,22),T(130,22)],'#cde6db',TEAL,1,extra='fill-opacity=".55" stroke-dasharray="4 4"')
line(*T(90,173),*T(90,30),TEAL,1.5,'marker-end="url(#arrow)"')
# Adult entrances.
rect(*T(-4,62),8*ps,61*ps,'#34494a')
rect(*T(176,62),8*ps,61*ps,'#34494a')
# Egg pod on separate bracket.
line(*T(180,90),*T(222,90),MUTED,4)
circle(*T(266,90),41*ps,'#dbe3ca',GOLD)
rect(*T(246,85),28*ps,6*ps,'#d4be83',GOLD)
# Plan annotations.
text(1205,1061,'REAR / CASSETTE',12,GOLD,700)
text(1210,1326,'FRONT / CAMERA',12,TEAL,700)
text(1527,1151,'EGG POD',13,GOLD,700)
lines(1527,1174,['Separate water.','Outside the adult','camera view.'],13,MUTED,20)
line(1499,1167,1518,1167,GOLD,1)
text(1440,1288,'A—A follows the',13,MUTED)
text(1440,1308,'camera centreline.',13,MUTED)
line(*T(90,-8),*T(90,0),MUTED,1.2)
line(*T(90,219),*T(90,231),MUTED,1.2)
text(1315,1068,'A',13,TEAL,700)
text(1315,1312,'A',13,TEAL,700)

# Footer: concept status and measurement boundaries are visible on the drawing.
line(40,1375,1760,1375,INK,1)
text(40,1406,'WHAT THIS MEASURES',13,TEAL,700,'letter-spacing="1.5"')
lines(40,1432,['Reviewed adult catch / valid trap-day. Egg index / collection period.','Not absolute mosquito density, species confirmation or infection status.'],16,INK,25)
text(940,1406,'BEFORE OUTDOOR USE',13,GOLD,700,'letter-spacing="1.5"')
lines(940,1432,['Validate capture, optics and counting. Use approved immature control.','No accuracy or dengue-warning benefit is established by this concept.'],16,INK,25)
text(40,1482,'Meta Global AI Developer Hackathon · Concept drawing only · Insect marks are illustrative, not measured data.',12,MUTED)
text(1758,1482,'VD / A / 01',12,MUTED,600,'text-anchor="end"')
add('</g></svg>')
svg='\n'.join(SVG)
(OUT/'VectorDock-concept.svg').write_text(svg,encoding='utf-8')

html='''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>VectorDock — trap concept A</title>
<style>
:root{--paper:#f7f6ef;--ink:#1c343a;--muted:#607277;--line:#cfdbd8;--teal:#087d78;--gold:#a46a22}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:"Segoe UI",sans-serif}
header{display:flex;align-items:center;justify-content:space-between;gap:24px;padding:22px 32px;border-bottom:1px solid var(--line)}
.brand{font:30px Georgia,serif}.eyebrow{font-size:11px;font-weight:700;letter-spacing:.13em;color:var(--teal)}
header p{font-size:13px;color:var(--muted);margin:7px 0 0}.actions,.views{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
button,.download{font:inherit;font-size:13px;padding:10px 15px;border:1px solid var(--line);background:transparent;color:var(--ink);cursor:pointer;text-decoration:none}
button:hover,.download:hover{border-color:var(--teal)}button:focus-visible,a:focus-visible{outline:3px solid var(--teal);outline-offset:3px}
button[aria-pressed="true"]{background:var(--ink);color:white;border-color:var(--ink)}
.toolbar{display:flex;justify-content:space-between;gap:20px;padding:16px 32px;align-items:center}.status{font-size:12px;color:var(--muted)}
#sheet{margin:0 24px 24px;border:1px solid var(--line);background:var(--paper)}#sheet svg{display:block;width:100%;height:auto;max-height:calc(100vh - 190px);min-height:460px}
.notes{display:grid;grid-template-columns:1.2fr 1fr;gap:38px;padding:24px 32px 40px;border-top:1px solid var(--line)}
h2{font:24px Georgia,serif;margin:0 0 14px}p,li{font-size:14px;line-height:1.65}ul{padding-left:20px}li{margin:8px 0}a{color:var(--teal)}details{padding:14px 0;border-bottom:1px solid var(--line)}summary{cursor:pointer;font-size:14px;font-weight:600}.small{font-size:12px;color:var(--muted)}
@media(max-width:800px){header,.toolbar{align-items:flex-start;flex-direction:column;padding:18px}.notes{grid-template-columns:1fr;padding:20px;gap:20px}#sheet{margin:0 10px 20px}#sheet svg{min-height:300px}.status{line-height:1.6}}
@media print{header,.toolbar,.notes{display:none}#sheet{margin:0;border:0}#sheet svg{max-height:none;min-height:0;width:100%}@page{size:landscape;margin:8mm}}
</style></head><body>
<header><div><div class="eyebrow">EPIKD / PHYSICAL PROTOTYPE</div><div class="brand">VectorDock · Concept A</div><p>A removable adult capture cassette, a separate egg pod, and a reusable camera module.</p></div>
<div class="actions"><a class="download" href="EpiKD-integration.html">Model integration</a><a class="download" href="VectorDock-concept.svg" download>Download SVG</a><button id="save-png">Download PNG</button><button id="print">Print drawing</button></div></header>
<div class="toolbar"><div class="views" role="group" aria-label="Drawing views"><button data-view="all" aria-pressed="true">All views</button><button data-view="assembly" aria-pressed="false">Assembly</button><button data-view="section" aria-pressed="false">Side section</button><button data-view="plan" aria-pressed="false">Top view</button></div><div class="status" role="status" id="status">Proposed dimensions · not fabrication-ready · no external assets required</div></div>
<main><div id="sheet">__SVG__</div>
<section class="notes"><div><h2>Designed for a working hackathon demo.</h2><p>The ESP32-CAM records a fixed adult capture surface. A server-side Meta SAM counter proposes detections. A reviewer confirms mosquito catches. The DHT22 records ambient air temperature and relative humidity. The egg pod uses a separate collection and imaging workflow.</p><p><strong>Measurement:</strong> new confirmed adult catches per valid trap-day. Repeated images of the same cassette are not new catches. Do not use pixel-covered area as a mosquito population estimate.</p><details><summary>Proposed packaging and first-build assumptions</summary><ul><li>Main body: 180 × 180 × 240 mm. Accessories extend beyond this footprint.</li><li>Adult cassette active area: 80 × 60 mm. Full-card focus and counting remain untested.</li><li>USB power and WiFi for the bench demo. Battery life is not estimated.</li><li>One ESP32-CAM. The egg pod has no automatic camera in this revision.</li><li>Dry camera pod, clear optical window, brief diffused lighting, and service access.</li></ul></details></div>
<div><h2>Boundaries before building.</h2><p>The enclosure is a concept, not a verified trap. Flat-card catch efficiency may differ from a conventional sticky-lined gravid trap. Co-located modules can compete for mosquitoes. Camera focus, condensation, species recognition and counting accuracy require tests.</p><p><strong>Safety:</strong> the screen is not a complete emergence-prevention system. Before field use, use a locally approved immature-control method according to its label and an appropriate servicing protocol. Do not release mosquitoes for a demo.</p><details><summary>Event context and sources</summary><ul><li><a href="https://cerebralvalley.ai/e/meta-ai-developer-hackathon" target="_blank" rel="noreferrer">Meta Global AI Developer Hackathon</a>: the event page lists a November 4, 9 PM ET submission deadline and SAM 3.1 access. This drawing does not establish eligibility or compliance with the official rules.</li><li><a href="https://doi.org/10.1371/journal.pntd.0008528" target="_blank" rel="noreferrer">Ong et al., 2020 — adult Aedes Gravitrap surveillance</a>: support for the adult gravid-trap approach, not validation of our changed geometry.</li><li><a href="https://github.com/espressif/esp32-camera" target="_blank" rel="noreferrer">Espressif camera driver</a>: OV2640 maximum 1600 × 1200; high-resolution capture requires PSRAM.</li></ul></details><p class="small">Concept A. No fabrication tolerances, electrical pin assignments, runtime guarantees or forecast gains are claimed.</p></div></section></main>
<script>
const drawing=document.querySelector('#sheet svg');
const views={all:[0,0,1800,1500],assembly:[35,130,1070,810],section:[30,940,1080,420],plan:[1110,940,660,420]};
document.querySelectorAll('[data-view]').forEach(button=>button.addEventListener('click',()=>{document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));drawing.setAttribute('viewBox',views[button.dataset.view].join(' '));}));
document.getElementById('print').addEventListener('click',()=>{drawing.setAttribute('viewBox',views.all.join(' '));document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view==='all')));window.print();});
document.getElementById('save-png').addEventListener('click',async()=>{
 const status=document.getElementById('status');status.textContent='Preparing full-sheet PNG…';
 const copy=drawing.cloneNode(true);copy.setAttribute('viewBox',views.all.join(' '));copy.setAttribute('width','1800');copy.setAttribute('height','1500');
 const blob=new Blob([new XMLSerializer().serializeToString(copy)],{type:'image/svg+xml;charset=utf-8'});const url=URL.createObjectURL(blob);const image=new Image();
 try{await new Promise((resolve,reject)=>{image.onload=resolve;image.onerror=reject;image.src=url;});const canvas=document.createElement('canvas');canvas.width=2400;canvas.height=2000;canvas.getContext('2d').drawImage(image,0,0,2400,2000);const png=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));if(!png)throw new Error('PNG export failed');const pngURL=URL.createObjectURL(png);const a=document.createElement('a');a.href=pngURL;a.download='VectorDock-concept.png';a.click();setTimeout(()=>URL.revokeObjectURL(pngURL),10000);status.textContent='PNG exported · all dimensions remain provisional';}
 catch(error){status.textContent='PNG export failed. Use Download SVG instead.';console.error(error);}finally{URL.revokeObjectURL(url);}
});
</script></body></html>'''.replace('__SVG__',svg)
(OUT/'index.html').write_text(html,encoding='utf-8')
print(f'Wrote {OUT / "VectorDock-concept.svg"}')
print(f'Wrote {OUT / "index.html"}')
