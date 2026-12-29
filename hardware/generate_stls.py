#!/usr/bin/env python3
"""Generate watertight STL files for the RADARHUB_R7 + LD2410S + LD6002B + UniKnect Gen1 Pro enclosure.

Sources:
  - hardware/RADARHUB_R7/pcb/PCB1_1.epcb2 (93.0x64.0x1.6mm, M3 holes 85.0x56.0mm)
  - LD2410S_用户手册_V1.04.pdf p.13 (20.0x20.0x1.2mm), 海凌科天线罩设计指南
  - LD6002B_规格书_V2.1.pdf p.5 (23.0x25.0x1.0mm + 26.0x11.5mm adapter + Dupont)
  - UniKnect_Gen1_Pro_硬件指导_V1.0.pdf (72.0x100.0x1.6mm), connector positions scaled from its board photo
  - User measurements: 4G back pins 10mm with Dupont plugs, 4G component side 15mm
  - User measurements: R7 top -> ESP32 top 16mm, R7 top -> tallest part 23mm
Material target: PETG. Every joint uses the same M3x14 screw + M3 hex nut (5.5 AF x 2.4), no heat-set inserts.
"""

import math
import os
import zipfile
import numpy as np
import manifold3d as m3d
import trimesh

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stl_3d_print")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- Measured heights (mm, relative to R7 top surface) ----------
TALL_MAX = 23.0        # tallest part above R7 (LM1085 / plug / harness), measured
ESP_MAX = 16.0         # ESP32 module top above R7, measured
TALL_GAP = 1.0         # min clearance from tallest part to front plate inner face

# ---------- UniKnect 4G stack (measured) ----------
# Component side faces the rear cover; 10mm stackable pins + Dupont plugs face the carrier.
U4_COMP_H = 15.0       # tallest part on 4G component side (incl. SMA)
DUPONT_H = 18.0        # 10mm pin + Dupont housing, measured from 4G pin-side surface
WIRE_BEND = 5.0        # room for Dupont wires to bend
REAR_GAP = 1.0
SMA_H = 4.0            # SMA barrel axis above 4G component surface (slot tolerates ±1)

# ---------- Covers & radomes ----------
COVER_T = 2.2          # cover plate thickness
LIP = 1.6              # rabbet depth (cover protrudes COVER_T - LIP)
PETG_ER = 2.6
R24_H = 12.4           # LD2410S antenna -> radome inner face, 1x wavelength @24.125GHz (Hi-Link guide)
R24_H_TOL = 1.2
R24_RADOME_T = 1.0     # ~1/8 wavelength in PETG @24GHz
R60_H = 12.5           # LD6002B antenna -> radome inner face, 5x half wavelength @60GHz
R60_RADOME_T = 1.6     # ~1/2 wavelength in PETG @60GHz (1.55), 8 layers @0.2mm

# ---------- Fasteners ----------
SCREW_L = 14.0         # the only screw: M3x14 (length under head; countersunk: overall)
NUT_AF, NUT_T = 5.5, 2.4
NUT_POCKET_AF = 5.8    # hex pocket across flats (FDM, nut pressed in by hand)
NUT_SLOT_T = 2.7       # pocket / side-slot height for a 2.4mm nut
NUT_D0 = 7.0           # cover columns: nut slot starts 7.0mm below the cover outer face
BOSS_R = 4.2           # boss radius around M3 holes
PILOT_R = 1.35         # Ø2.7 M3 thread-forming pilot in PETG (60G clip only)
CLEAR_R = 1.70         # Ø3.4 M3 clearance
SPACER_R = 4.5         # Ø9 printed 4G spacer with a hex nut pocket in both ends
WASHER_T = 1.2         # printed washer under the 4G top screws (carrier slots are oversized)

# ---------- Layout ----------
W_OUT, H_OUT = 148.0, 116.0
WALL = 3.0
W_IN, H_IN = W_OUT - 2 * WALL, H_OUT - 2 * WALL  # 142.0 x 110.0
Z_SPINE_BACK = -1.5                               # carrier back face (Z_asm)
TOL = 0.30                                        # FDM mating clearance
R7_TOP = Z_SPINE_BACK + 8.0 + 1.6                 # standoff top 6.5 + PCB 1.6 = 8.1
R24_FRONT = R7_TOP + 12.2                         # LD2410S on J2 header, parallel to R7

U4_GAP = DUPONT_H + WIRE_BEND                     # carrier back -> 4G pin-side surface (spacer length)
U4_BACK = Z_SPINE_BACK - U4_GAP                   # 4G pin-side surface (Z_asm)
U4_COMP = U4_BACK - 1.6                           # 4G component surface (Z_asm)
SMA_Z = U4_COMP - SMA_H
Z_MIN = round(U4_COMP - U4_COMP_H - REAR_GAP - LIP, 2)
Z_MAX = round(max(
    R7_TOP + max(TALL_MAX, ESP_MAX) + TALL_GAP + LIP,
    R24_FRONT + R24_H + R24_RADOME_T - (COVER_T - LIP),
), 2)
SHELL_D = Z_MAX - Z_MIN                           # Z_print = Z_asm - Z_MIN
FRONT_OUT = Z_MAX + (COVER_T - LIP)               # front cover outer face (Z_asm)
FRONT_IN = Z_MAX - LIP                            # front plate inner face (Z_asm)
R24_H_ACT = FRONT_OUT - R24_RADOME_T - R24_FRONT
if abs(R24_H_ACT - R24_H) > R24_H_TOL:
    raise ValueError(f"24G radome distance {R24_H_ACT:.2f} out of {R24_H}±{R24_H_TOL}")
R60_FRONT = FRONT_OUT - R60_RADOME_T - R60_H      # LD6002B antenna face (Z_asm)
C60_SEAT = R60_FRONT - 1.0 - Z_SPINE_BACK         # 60G PCB seat, carrier print Z
C60_TOP = C60_SEAT + 0.9                          # rim 0.1 below PCB top -> clip clamps PCB

R7_X0, R7_Y0 = -62.0, -45.0                       # R7 X[-62..31], Y[-45..19]
ESP_X = R7_X0 + 24.30
R24_X, R24_Y = R7_X0 + 78.01, R7_Y0 + 48.50
C60_X, C60_Y = 50.50, 3.50
C60_W, C60_H = 33.4, 34.4                         # 60G tower footprint
CLIP60_DY, CLIP60_W = 14.8, 7.0                   # retaining bar: screws 0.55mm clear of the 25mm module edge
U4_X, U4_Y = -26.0, -1.0                          # UniKnect X[-62..10], Y[-51..49], component side faces rear


def u4_xy(u, v):
    """UniKnect photo coords (u from component-side left edge, v from SMA edge) -> Z_asm XY (mirrored)."""
    return U4_X + 36.0 - u, U4_Y + 50.0 - v


SMA_U = (21.3, 40.4, 53.7)                        # 3x SMA (MAIN / GNSS / WIFI_SCAN), from photo
DC_U, USBC_U, SIM_U = 20.5, 33.7, 47.3            # bottom-edge J201 / J403 / USIM1 centres, from photo
SMA_SLOT = 11.0                                   # lets the antenna nut screw in past the wall
SMA_X = tuple(u4_xy(u, 0)[0] for u in SMA_U)
U4_HOLES = [u4_xy(u, v) for u in (3.6, 68.4) for v in (3.0, 97.0)]
R7_HOLES = [(4.0, 4.0), (89.0, 4.0), (4.0, 60.0), (89.0, 60.0)]

LID_BOSSES = [(-67.2, -51.2), (67.2, -51.2), (-67.2, 51.2), (67.2, 51.2)]
CARRIER_LUGS = [(-67.2, -36.0), (67.2, -36.0), (-67.2, 36.0), (67.2, 36.0)]

# Front radome pockets (Z_asm XY), split between the two radars with a 3mm rib
_SPLIT_X = (R24_X + C60_X) / 2
R24_POCKET = (R24_X - 27.0, _SPLIT_X - 1.5, R24_Y - 27.0, R24_Y + 27.0)
R60_POCKET = (_SPLIT_X + 1.5, 64.0, C60_Y - 27.0, C60_Y + 27.0)


def rounded_rect_pts(w, h, r, n_arc=10):
    r = max(0.05, min(r, w / 2 - 0.05, h / 2 - 0.05))
    cx, cy = w / 2 - r, h / 2 - r
    corners = [(cx, cy, 0.0), (-cx, cy, math.pi / 2), (-cx, -cy, math.pi), (cx, -cy, 1.5 * math.pi)]
    pts = []
    for x0, y0, a0 in corners:
        for i in range(n_arc):
            a = a0 + (math.pi / 2) * (i / n_arc)
            pts.append((x0 + r * math.cos(a), y0 + r * math.sin(a)))
    return pts


def rbox(w, h, d, r=3.0, center_z=False):
    cs = m3d.CrossSection([rounded_rect_pts(w, h, r)])
    solid = m3d.Manifold.extrude(cs, d)
    if center_z:
        solid = solid.translate([0, 0, -d / 2])
    return solid


def box_at(w, h, d, x=0.0, y=0.0, z=0.0):
    """Box centered in X,Y and spanning [z, z+d] in Z."""
    return m3d.Manifold.cube([w, h, d], True).translate([x, y, z + d / 2])


def cyl_at(r, d, x=0.0, y=0.0, z=0.0, seg=36):
    return m3d.Manifold.cylinder(d, r, r, seg, False).translate([x, y, z])


def cone_at(r1, r2, d, x=0.0, y=0.0, z=0.0, seg=36):
    return m3d.Manifold.cylinder(d, r1, r2, seg, False).translate([x, y, z])


def hex_at(af, d, x=0.0, y=0.0, z=0.0, ang=0.0):
    """Hex prism (flats parallel to local X), spanning [z, z+d]."""
    return m3d.Manifold.cylinder(d, af / math.sqrt(3), af / math.sqrt(3), 6, False).rotate([0, 0, ang]).translate([x, y, z])


def nut_slot(x, y, z, ang, reach=12.0):
    """Side-entry M3 nut trap: hex pocket on the screw axis + channel toward angle `ang` (deg)."""
    s = hex_at(NUT_POCKET_AF, NUT_SLOT_T) + box_at(reach, NUT_POCKET_AF, NUT_SLOT_T, reach / 2, 0.0, 0.0)
    return s.rotate([0, 0, ang]).translate([x, y, z])


def obround_z(w, h, d, x=0.0, y=0.0, z=0.0):
    """Stadium/obround through-slot along Z."""
    if w >= h:
        r = h / 2
        dx = (w - h) / 2
        c1 = cyl_at(r, d, -dx, 0, 0)
        c2 = cyl_at(r, d, dx, 0, 0)
        mid = box_at(max(0.01, w - h), h, d, 0, 0, 0) if w > h else c1
        s = c1 + c2 + mid
    else:
        r = w / 2
        dy = (h - w) / 2
        c1 = cyl_at(r, d, 0, -dy, 0)
        c2 = cyl_at(r, d, 0, dy, 0)
        mid = box_at(w, max(0.01, h - w), d, 0, 0, 0)
        s = c1 + c2 + mid
    return s.translate([x, y, z])


def save_and_verify(name, solid):
    mesh = solid.to_mesh()
    verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    # Shift min Z cleanly to Z = 0.000 on print bed
    bmin = tm.bounds[0]
    tm.apply_translation([0.0, 0.0, -bmin[2]])
    out_path = os.path.join(OUT_DIR, name)
    tm.export(out_path, file_type="stl")
    ext = tm.extents
    vol_cm3 = tm.volume / 1000.0
    wt = tm.is_watertight
    print(f"  [{'OK' if wt else 'WARN'}] {name:36s} | {ext[0]:6.2f} x {ext[1]:6.2f} x {ext[2]:5.2f} mm | "
          f"vol={vol_cm3:6.2f} cm³ | tris={len(tm.faces):6d} | watertight={wt}")
    if not wt:
        raise RuntimeError(f"Mesh {name} is NOT watertight!")
    return out_path, tm


def u4_mount_holes(free=True):
    r7 = [(R7_X0 + hx, R7_Y0 + hy) for hx, hy in R7_HOLES]
    ok = lambda p: all(math.hypot(p[0] - q[0], p[1] - q[1]) > BOSS_R + 4.5 for q in r7)
    return [p for p in U4_HOLES if ok(p) == free]


# ---------- PART 1: 01_outer_shell_body.stl ----------
def build_outer_shell():
    # Z_print = Z_asm - Z_MIN (0 .. 45.1 mm)
    zp = lambda z_asm: z_asm - Z_MIN
    outer = rbox(W_OUT, H_OUT, SHELL_D, r=6.0)
    inner = rbox(W_IN, H_IN, SHELL_D + 2.0, r=3.2).translate([0, 0, -1.0])
    shell = outer - inner

    # Front & Rear 1.6mm rabbet step lips for flush covers
    rab_w, rab_h = W_IN + 3.2, H_IN + 3.2  # 137.2 x 105.2
    shell -= rbox(rab_w, rab_h, 2.0, r=4.6).translate([0, 0, -0.4])
    shell -= rbox(rab_w, rab_h, 2.0, r=4.6).translate([0, 0, SHELL_D - 1.6])

    # 4x corner columns; cover tongue pads sit 0.2mm above column ends.
    # Each end: Ø3.4 screw hole + side-entry nut slot (opens toward the box interior), nut 7.0..9.6 below cover face.
    col_z0, col_z1 = LIP + 1.6 + 0.2, SHELL_D - LIP - 1.6 - 0.2
    face_r, face_f = -(COVER_T - LIP), SHELL_D + (COVER_T - LIP)
    for bx, by in LID_BOSSES:
        sx = 1.0 if bx > 0 else -1.0
        sy = 1.0 if by > 0 else -1.0
        col = (
            cyl_at(BOSS_R, col_z1 - col_z0, bx, by, col_z0)
            + box_at(7.6, 7.6, col_z1 - col_z0, bx + sx * 3.2, by + sy * 3.2, col_z0)
        )
        shell += (col ^ outer)
        ang = math.degrees(math.atan2(-sy, -sx))
        shell -= cyl_at(CLEAR_R, SCREW_L + 2.0 - face_r + 1.0, bx, by, -1.0)
        shell -= cyl_at(CLEAR_R, SCREW_L + 2.0 + 1.0, bx, by, face_f - SCREW_L - 2.0)
        shell -= nut_slot(bx, by, face_r + NUT_D0, ang)
        shell -= nut_slot(bx, by, face_f - NUT_D0 - NUT_SLOT_T, ang)

    # 4x stop lugs in front of the carrier (carrier + 4G slide in from the rear).
    # Shell prints front-rim down, so the 45° chamfer faces the bed. M3x14 from the carrier back face,
    # nut in a side slot (opens toward the box centre, 3.0mm above the carrier contact face).
    z_stop = zp(Z_SPINE_BACK + 3.0) + 0.15
    for lx, ly in CARRIER_LUGS:
        lug = (
            cyl_at(BOSS_R, 6.5, lx, ly, z_stop)
            + box_at(4.0, 8.0, 0.5, 72.0 if lx > 0 else -72.0, ly, z_stop + 13.0)
        ).hull()
        shell += (lug ^ outer)
        shell -= cyl_at(CLEAR_R, 14.0, lx, ly, z_stop - 0.5)
        shell -= nut_slot(lx, ly, z_stop + 3.0, 180.0 if lx > 0 else 0.0)

    # --- ALL 7 REAL POWER / USB / SIM / SMA CUTOUTS ---
    # Bottom wall is Y in [-58 .. -55]. Cut along Y with counterbores for thick cable overmolds!
    def cut_bottom(cx, z_asm, w, dz, cb_extra=2.5):
        nonlocal shell
        zc = zp(z_asm)
        shell -= box_at(w, 10.0, dz, cx, -56.5, zc - dz / 2)
        shell -= box_at(w + cb_extra, 1.5, dz + cb_extra, cx, -57.3, zc - (dz + cb_extra) / 2)

    cut_bottom(ESP_X, 21.8, 27.5, 11.0)    # [底孔1] ESP32-S3 Dual Type-C (USB + UART)
    cut_bottom(R7_X0 + 45.2, 13.5, 11.0,  9.5)    # [底孔2] R7 J1 External 5V 2-Wire Cable
    cut_bottom(u4_xy(DC_U, 0)[0], U4_COMP - 6.0, 12.5, 13.5)          # [底孔3] 4G J201 DC-005
    cut_bottom(u4_xy(USBC_U, 0)[0], U4_COMP - 1.65, 10.4, 8.5, 1.0)   # [底孔4] 4G J403 Type-C
    cut_bottom(u4_xy(SIM_U, 0)[0], U4_COMP - 1.4, 12.8, 5.2, 1.0)     # [底孔5] 4G USIM1 Nano-SIM

    # [顶孔] 3x SMA: U-slots open to the rear rim (SMA slides in from the rear), Ø10 nut counterbore
    for sx in SMA_X:
        z0, z1 = -1.0, zp(SMA_Z) + 1.0
        slot = box_at(SMA_SLOT, 10.0, z1 - z0, sx, 56.5, z0) + \
            m3d.Manifold.cylinder(10.0, SMA_SLOT / 2, SMA_SLOT / 2, 40, True).rotate([-90, 0, 0]).translate([sx, 56.5, z1])
        shell -= slot
    for i in range(6):
        shell -= box_at(3.2, 10.0, 9.0, 14.0 + i * 6.5, 56.5, zp(10.0))

    return shell
# ---------- PART 2: 02_internal_carrier_plate.stl ----------
def build_internal_carrier():
    # Printed 100% FLAT on bed: Z_print = 0 is Z_asm = -1.50 (back face)!
    cw, ch = W_IN - 2 * TOL, H_IN - 2 * TOL  # 133.4 x 101.4 mm
    plate = rbox(cw, ch, 3.0, r=2.8)

    # Full corner notches clearing the 4 corner lid columns in Part 1 cleanly (zero sliver islands!)
    for bx, by in LID_BOSSES:
        sx = 1.0 if bx > 0 else -1.0
        sy = 1.0 if by > 0 else -1.0
        plate -= (
            cyl_at(5.0, 30.0, bx, by, -1.0)
            + box_at(12.0, 10.0, 30.0, bx + sx * 6.0, by, -1.0)
            + box_at(10.0, 12.0, 30.0, bx, by + sy * 6.0, -1.0)
            + box_at(12.0, 12.0, 30.0, bx + sx * 6.0, by + sy * 6.0, -1.0)
        )

    # 4x M3 through-holes (Ø3.4mm) aligning with Part 1 internal shelf lugs
    for lx, ly in CARRIER_LUGS:
        plate += (cyl_at(5.0, 3.0, lx, ly, 0.0) ^ rbox(cw, ch, 3.0, r=2.8))
        plate -= cyl_at(CLEAR_R, 10.0, lx, ly, -1.0)

    # 4x Integrated 8.00 mm tall M3 Standoff Bosses for RADARHUB_R7 (exact 85.00 x 56.00 mm grid!)
    # Top of standoff = Z_print 8.00 mm (Z_asm +6.50 -> R7 front +8.10 -> LD2410S front +20.30 mm)
    # M3x14 from the R7 top, captive hex nut pressed into the back face (tip sticks out 4.4mm behind)
    for hx, hy in R7_HOLES:
        px, py = R7_X0 + hx, R7_Y0 + hy
        plate += cyl_at(BOSS_R, 8.0, px, py, 0.0)
        plate -= cyl_at(CLEAR_R, 10.0, px, py, -0.5)
        plate -= hex_at(NUT_POCKET_AF, NUT_SLOT_T, px, py, -0.01)

    # 60G LD6002B tower: PCB seat height set by R60_H radome spacing
    tower_outer = rbox(C60_W, C60_H, C60_TOP, r=2.2).translate([C60_X, C60_Y, 0.0])
    for sx in (-12.5, 12.5):  # Ø7 bosses so the clip pilots keep a 2mm wall
        tower_outer += cyl_at(3.5, C60_TOP, C60_X + sx, C60_Y + CLIP60_DY, 0.0)
    plate += (tower_outer ^ rbox(cw, ch, 30.0, r=2.8))
    plate -= box_at(23.50, 25.50, 5.0, C60_X, C60_Y, C60_SEAT)
    # Clearance under 60G for backside ICs (leaves two upper corner seats)
    plate -= box_at(15.0, 22.0, C60_TOP, C60_X, C60_Y, 3.0)
    # Through-window for 26.0x11.5 adapter board + Dupont plugs
    plate -= box_at(26.8, 15.0, 30.0, C60_X, C60_Y - 6.8, -1.0)
    # 2x M3 thread-forming pilots for the 60G retaining bar (M3x14 goes 11.4mm into the tower)
    for sx in (-12.5, 12.5):
        plate -= cyl_at(PILOT_R, 13.0, C60_X + sx, C60_Y + CLIP60_DY, C60_TOP - 12.5)

    # Open right-bottom wire-routing window (for J3 6-pin XH & J4 4-pin I2C harnesses!)
    plate -= rbox(32.0, 34.0, 10.0, r=3.0).translate([46.0, -31.0, -1.0])
    # Left J6/J8 harness slot X[-69..-63] (R7 left edge X=-62): two bundles pass with R4 bends
    plate -= rbox(6.0, 36.0, 10.0, r=1.5).translate([-66.0, -10.0, -1.0])
    # 6x U2 LM1085 thermal convection slots
    for i in range(6):
        plate -= rbox(2.8, 15.0, 10.0, r=1.0).translate([R7_X0 + 49.0 + i * 5.2, -36.0, -1.0])

    # UniKnect M3 holes (oversized 5.2x7.2 for photo-derived spacing); skip any that hits an R7 standoff
    for hx, hy in u4_mount_holes():
        plate -= rbox(5.0, 6.4, 10.0, r=2.0).translate([hx, hy, -1.0])

    return plate


# ---------- PART 3 & 4: Front Radome Cover & Rear Ventilated Cover ----------
def build_cover(is_front=True):
    # Printed outer face down. Cover coords: z=0 outer face, front cover X is mirrored (x = -X_asm).
    fw, fh = W_IN + 3.2 - 2 * TOL, H_IN + 3.2 - 2 * TOL
    tw, th = W_IN - 2 * TOL, H_IN - 2 * TOL
    tongue_ring = rbox(tw, th, LIP, r=2.8) - rbox(tw - 6.0, th - 6.0, LIP + 0.4, r=2.0).translate([0, 0, -0.1])
    for bx, by in LID_BOSSES:
        xb = -bx if is_front else bx
        tongue_ring += (cyl_at(BOSS_R, LIP, xb, by, 0.0) ^ rbox(tw, th, LIP, r=2.8))
    cover = rbox(fw, fh, COVER_T, r=4.4) + tongue_ring.translate([0, 0, COVER_T])

    for bx, by in LID_BOSSES:
        xb = -bx if is_front else bx
        cover -= cyl_at(CLEAR_R, 10.0, xb, by, -1.0)
        cover -= cone_at(3.3, CLEAR_R, 1.6, xb, by, -0.01)  # M3 countersunk (DIN 7991)

    if is_front:
        # Closed radomes, thinned from the inside (no bridging when printed face down)
        for (x0, x1, y0, y1), t in ((R24_POCKET, R24_RADOME_T), (R60_POCKET, R60_RADOME_T)):
            cover -= rbox(x1 - x0, y1 - y0, 10.0, r=3.0).translate([-(x0 + x1) / 2, (y0 + y1) / 2, t])
        cover -= rbox(8.0, 2.2, 10.0, r=0.8).translate([-(R7_X0 + 71.0), R7_Y0 + 4.0, -1.0])  # D1 LED slot
    else:
        tab_top = (SMA_Z - 3.18 - 1.0) - Z_MIN + (COVER_T - LIP)   # fills SMA U-slot below the barrel
        for sx in SMA_X:
            cover += box_at(SMA_SLOT - 0.6, 3.2, tab_top - COVER_T + 0.01, sx, 56.3, COVER_T - 0.01)
        for row_y in (-22.0, 22.0):
            for i in range(9):
                cover -= rbox(2.8, 24.0, 10.0, r=1.2).translate([-44.0 + i * 7.0, row_y, -1.0])
    return cover


# ---------- PART 5A: desktop feet x2 (U channel, printed on side, no supports) ----------
def build_desktop_stand():
    box_d = SHELL_D + 2 * (COVER_T - LIP)
    cw = box_d + 0.6
    half = max(50.0, cw / 2 + 22.0)
    pts = [(-half, 0.0), (half, 0.0), (half, 4.0), (cw / 2 + 5.0, 18.0), (-cw / 2 - 5.0, 18.0), (-half, 4.0)]
    prof = m3d.CrossSection([pts]) - m3d.CrossSection.square([cw, 20.0]).translate([-cw / 2, 4.0])
    foot = m3d.Manifold.extrude(prof, 16.0)
    return foot + foot.translate([0.0, 26.0, 0.0])


# ---------- PART 5B/5C: partition hook clamp (M3x14 thumb screws reach 8mm -> two gap sizes) ----------
CLAMP_BAR_T = 5.0
CLAMP_JAW_T = 6.0
CLAMP_VARIANTS = (("05B_partition_clamp_16-23mm.stl", 24.0), ("05C_partition_clamp_23-30mm.stl", 31.0))


def build_partition_clamp(gap):
    bt, jaw_t = CLAMP_BAR_T, CLAMP_JAW_T
    bar = rbox(142.0, 14.0, bt, r=3.0)
    for bx in (-67.2, 67.2):
        bar -= cyl_at(CLEAR_R, 10.0, bx, 0.0, -1.0)
        bar -= cyl_at(3.25, 10.0, bx, 0.0, 1.6)  # Ø6.5 counterbore, 1.6 floor: head below the partition face
    z0j = bt + gap
    jaw = box_at(76.0, 42.0, z0j + jaw_t, 0.0, -14.0, 0.0) - box_at(78.0, 36.0, gap, 0.0, -18.0, bt)
    for sx in (-22.0, 22.0):
        jaw -= cyl_at(CLEAR_R, jaw_t + 2.0, sx, -22.0, z0j - 1.0)
        jaw -= nut_slot(sx, -22.0, z0j + 1.5, -90.0, reach=16.0)  # nut slides in from the jaw front edge
    # Rotate so the U opens upward on the bed: support-free
    return (bar + jaw).rotate([-90, 0, 0])


# ---------- PART 6: 06_60g_clip_and_m3_spacers.stl ----------
def build_accessories():
    # 1x 60G Top Retaining Bar (30.0 x 6.0 x 2.6 mm, holes 25.0 mm apart, does NOT cover antenna!)
    clip = rbox(30.0, CLIP60_W, 2.6, r=2.0) - box_at(18.0, 3.5, 1.2, 0.0, -1.5, 0.0)
    for sx in (-12.5, 12.5):
        clip -= cyl_at(1.70, 6.0, sx, 0.0, -1.0)
    parts = clip.translate([0.0, 14.0, 0.0])
    # 4 identical UniKnect spacers (length U4_GAP, Ø9, hex nut pocket in both ends) + washers for the top screws
    n_bolt = len(u4_mount_holes(True))
    for i in range(len(U4_HOLES)):
        x = -22.5 + i * 15.0
        sp = cyl_at(SPACER_R, U4_GAP, x, -6.0, 0.0) - cyl_at(CLEAR_R, U4_GAP + 2, x, -6.0, -1.0)
        sp -= hex_at(NUT_POCKET_AF, NUT_SLOT_T, x, -6.0, -0.01) + hex_at(NUT_POCKET_AF, NUT_SLOT_T, x, -6.0, U4_GAP - NUT_SLOT_T + 0.01)
        parts += sp
    for i in range(n_bolt):
        x = -15.0 + i * 15.0
        parts += cyl_at(SPACER_R, WASHER_T, x, -20.0, 0.0) - cyl_at(CLEAR_R, 4.0, x, -20.0, -1.0)
    return parts


def main():
    print(f"=== Z_MAX={Z_MAX:.2f}  shell depth={SHELL_D:.2f}  24G H={R24_H_ACT:.2f}  60G seat(print)={C60_SEAT:.2f} ===")
    jobs = [
        ("01_outer_shell_body.stl", build_outer_shell().rotate([180, 0, 0])),  # front rim on bed
        ("02_internal_carrier_plate.stl", build_internal_carrier()),
        ("03_front_radar_faceplate.stl", build_cover(is_front=True)),
        ("04_rear_vent_cover.stl", build_cover(is_front=False)),
        ("05A_desktop_stand_feet_x2.stl", build_desktop_stand()),
        *[(n, build_partition_clamp(gp)) for n, gp in CLAMP_VARIANTS],
        ("06_60g_clip_and_m3_spacers.stl", build_accessories()),
    ]
    saved = []
    for fname, solid in jobs:
        p, tm = save_and_verify(fname, solid)
        saved.append((fname, p, tm))

    zip_path = os.path.join(OUT_DIR, "RADARHUB_R7_3D_Print_STLs.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname, p, _ in saved:
            zf.write(p, arcname=fname)
    print(f"=== Packaged ZIP: {zip_path} ({os.path.getsize(zip_path)//1024} KB) ===")


if __name__ == "__main__":
    main()
