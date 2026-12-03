# The mathematics behind FindMyStuff

Every algorithm below is implemented from first principles in
[`findmystuff/algorithms`](../findmystuff/algorithms) and
[`findmystuff/core`](../findmystuff/core) with NumPy, and unit-tested
(the Hungarian solver is checked against SciPy and brute force; the homography
solver against OpenCV).

1. [Intersection over Union](#1-intersection-over-union)
2. [Kalman filtering](#2-kalman-filtering)
3. [Hungarian assignment](#3-hungarian-assignment)
4. [Homography and A4 calibration](#4-homography-and-a4-calibration)
5. [Spatial coordinate estimation](#5-spatial-coordinate-estimation)
6. [Re-identification by appearance](#6-re-identification-by-appearance)
7. [Temporal event processing](#7-temporal-event-processing)
8. [Confidence-based memory updating](#8-confidence-based-memory-updating)
9. [Lost-object search](#9-lost-object-search)

---

## 1. Intersection over Union

For axis-aligned boxes $A, B$ given as $(x_1, y_1, x_2, y_2)$:

$$
\mathrm{IoU}(A,B) = \frac{|A\cap B|}{|A\cup B|} = \frac{|A\cap B|}{|A| + |B| - |A\cap B|}
$$

with $|A\cap B| = \max(0, \min(x_2^A,x_2^B) - \max(x_1^A,x_1^B)) \cdot \max(0, \min(y_2^A,y_2^B)-\max(y_1^A,y_1^B))$.

`iou_matrix` computes all $N \times M$ pairs with broadcasting. The tracker uses
$1 - \mathrm{IoU}$ as its geometric cost.

## 2. Kalman filtering

Each track carries a constant-velocity model of its box centre, width and height.

State $x = [c_x, c_y, w, h, \dot c_x, \dot c_y, \dot w, \dot h]^\top$, measurement $z = [c_x, c_y, w, h]^\top$.

$$
F = \begin{bmatrix} I_4 & \Delta t\, I_4 \\ 0 & I_4 \end{bmatrix},\qquad
H = \begin{bmatrix} I_4 & 0 \end{bmatrix}
$$

**Predict:** $\;x^- = Fx,\quad P^- = FPF^\top + Q$

**Update:**

$$
\begin{aligned}
y &= z - Hx^- &&\text{innovation}\\
S &= HP^-H^\top + R &&\text{innovation covariance}\\
K &= P^-H^\top S^{-1} &&\text{Kalman gain}\\
x &= x^- + Ky\\
P &= (I-KH)P^-(I-KH)^\top + KRK^\top &&\text{Joseph form}
\end{aligned}
$$

The Joseph form keeps $P$ symmetric positive-definite despite rounding.
$Q$ and $R$ scale with box size (as in DeepSORT), so a 20 px key ring and a
300 px laptop get proportionate uncertainty. $Q$ also scales with the real
$\Delta t$ between frames, so the filter behaves when the frame rate varies.

**Gating.** The squared Mahalanobis distance $d^2 = y^\top S^{-1} y$ follows a
$\chi^2$ distribution with 4 degrees of freedom. When a detection has zero
IoU with a track and $d^2 > 13.28$ (the 99 % quantile), the pair is forbidden.

## 3. Hungarian assignment

Each frame, tracks (rows) must be matched to detections (columns). The cost is

$$
C_{ij} = w_{\mathrm{iou}}\,(1-\mathrm{IoU}_{ij}) + w_{\mathrm{app}}\,\frac{1-\cos(f_i, f_j)}{2}
$$

with $C_{ij} = 10^6$ for different classes or gated pairs. We want the
one-to-one matching $\sigma$ minimising $\sum_i C_{i\sigma(i)}$.

`hungarian.py` implements the $O(n^3)$ shortest-augmenting-path version of
Kuhn–Munkres with row potentials $u$ and column potentials $v$. It maintains

* **dual feasibility** $u_i + v_j \le C_{ij}$ for all $i, j$, and
* **complementary slackness** $u_i + v_j = C_{ij}$ for every matched pair.

Each row is added by growing an alternating tree along *tight* edges (zero
reduced cost $C_{ij} - u_i - v_j$). When no tight edge reaches a free column,
the potentials shift by the minimum slack $\delta$, which creates a new tight
edge without breaking feasibility. When every row is matched, LP duality
proves the matching optimal. Rectangular matrices are solved on their
transpose when there are more rows than columns. After solving, pairs with
$C_{ij} >$ `max_cost` are rejected; those tracks age and those detections
start new tracks.

The memory layer reuses the same solver to bind tracks to registered objects
(see §6).

## 4. Homography and A4 calibration

Points on one plane map to the image of that plane by a homography
$H \in \mathbb{R}^{3\times3}$ (8 degrees of freedom):

$$
s\begin{bmatrix}x'\\y'\\1\end{bmatrix} = H\begin{bmatrix}x\\y\\1\end{bmatrix}
$$

**Normalised DLT.** Each correspondence $(x,y)\leftrightarrow(x',y')$ gives two
linear equations in the nine entries $h$ of $H$:

$$
\begin{bmatrix}
-x & -y & -1 & 0 & 0 & 0 & x'x & x'y & x'\\
0 & 0 & 0 & -x & -y & -1 & y'x & y'y & y'
\end{bmatrix} h = 0
$$

Stack them into $A$ ($2n \times 9$, $n \ge 4$); $h$ is the right singular
vector of $A$ with the smallest singular value. Before that, both point sets
are normalised (centroid at the origin, mean distance $\sqrt2$) with
similarity transforms $T, T'$, and afterwards $H = T'^{-1}\hat H T$. Without
normalisation, pixel coordinates in the hundreds make $A$ badly conditioned
(Hartley, 1997).

**A4 calibration.** ISO 216 fixes A4 at exactly 210 × 297 mm. Lay a sheet on the
surface, locate its four corners in the image, and you have four exact
correspondences to $(0,0), (21,0), (21,29.7), (0,29.7)$ cm. If the sheet's
top-left corner is at $o$ in room coordinates and the sheet is rotated by
$\theta$, the room-frame corners are $o + R_\theta\,c_k$.

Automatic corner detection (`detect_a4_corners`):

1. mask bright, unsaturated pixels ($V > 190$, $S < 45$ in HSV): white paper,
2. find contours and approximate them by polygons,
3. keep convex quadrilaterals that are fully inside the frame and whose side ratio is close to $\sqrt2$,
4. refine the corners to sub-pixel accuracy with `cornerSubPix`.

In the simulator, where the true camera is known, this recovers the
image→floor mapping with a mean error of **about 3 cm across a 5 × 4 m room**
from a sheet only ~45 px wide (measured by `scripts/evaluate_simulation.py`).

**Limitation.** A homography is exact for one plane only. A point at height $h$
above the calibrated plane is displaced roughly in proportion to $h$ (and to
how far the camera is tilted). Objects on a 75 cm table, when the floor was
calibrated, are misplaced. Workarounds: calibrate on the surface you care
most about, use a near-overhead camera, or calibrate one homography per
surface (on the [roadmap](../README.md#roadmap)).

## 5. Spatial coordinate estimation

For each confirmed track, the Kalman-smoothed box is reduced to an anchor point:
the box centre for a top-down camera, or the bottom-centre for an angled camera
looking at objects standing on the calibrated plane. The anchor is mapped
through $H$ (with perspective division) to room centimetres.

The zone is the polygon containing the point (even–odd ray casting). When
zones overlap, the smallest wins (a tray on a table). A point just outside
every zone snaps to the nearest zone within `zone_snap_cm`, which absorbs
calibration error at zone edges. Uncalibrated systems fall back to a linear
stretch of the image onto the room rectangle, which is good enough for zone-level
answers from an overhead camera.

## 6. Re-identification by appearance

A detector says *cell phone*, not *my phone*. Each detection crop is described
by a 157-D vector computed over a **soft foreground mask**. The median colour
of the crop's border is taken as background, and each pixel is weighted by its
colour distance from it, times a centred Gaussian. Without the mask, the
table or floor under an object dominates the descriptor, and the same object
looks different on different surfaces.

| Block | Size | Purpose |
|---|---|---|
| hue × saturation histogram (16 × 8), mask-weighted, square-rooted | 128 | colour identity, insensitive to brightness |
| mean colour of centre disc, middle ring and outer ring | 9 | layout, rotation-invariant by construction (hue averaged on the circle) |
| gradient-orientation histogram, shifted so the dominant bin is first | 16 | texture and shape, rotation-invariant |
| elongation (from second moments), fill ratio, brightness mean and spread | 4 | coarse shape |

Blocks are L2-normalised and weighted; vectors are compared by cosine similarity.

Measured on the simulator, over 15 positions and rotations per object:

| | same object, minimum | different object, maximum |
|---|---|---|
| first version (3 × 3 grid, no mask) | 0.53 – 0.66 | 0.65 – 0.72 |
| current version | 0.83 – 0.92 | 0.40 – 0.47 |

The first version's ranges overlapped, which caused real identity swaps (below).

Binding a track $t$ to a registered object $o$ of the same class scores

$$
s(t,o) = w_a \max(\cos(f_t, p_o), 0) + w_\ell\left(\tfrac12 + \tfrac12 e^{-\|x_t - x_o\|^2/2\sigma^2}\right) + w_c\, c_t
$$

Association runs in two stages, each solved with the Hungarian algorithm on
$1 - s$, with pairs below `min_match_score` rejected:

1. **Objects with a learned appearance** compete on the full score.
2. **Objects registered by name only** (no prototype yet) may claim leftover
   tracks of their class, scored on location and confidence. They may *not*
   claim a track whose similarity to any known object of that class is
   $\ge 0.6$; that track is almost certainly the known object, re-found.

Two bugs found by the simulation tools shaped this design:

* With a plain Gaussian location term, an object that had moved across the room
  scored lower than a never-seen object of the same class, so moved *Keys*
  were bound to *Spare keys*. The location term is now bounded below by ½:
  objects move, and distance must not veto a strong appearance match.
* In a 24-hour replay, a weak appearance match (with the old features)
  for the moved *Keys* lost to the neutral score of the name-only *Spare keys*.
  Better features and the two-stage rule fixed it. The same replay now has
  **0 wrong bindings in about 48,000 track-frames**.

An object whose bound track is alive but not visible this frame counts as
free, so a fast-moving object that spawned a new track is re-claimed at once.
Each prototype adapts slowly to confident matches only:
$p_o \leftarrow \mathrm{normalise}((1-\beta)p_o + \beta f_t)$ with $\beta = 0.05$.

## 7. Temporal event processing

Raw positions flicker. A new location is held as *pending* and committed only
after it has persisted for `commit_after_s` seconds **and** `min_observations`
frames. The committed position is the per-axis **median** of the pending
observations, which rejects outliers. Commits emit events:

| Event | Condition |
|---|---|
| `first_seen` | first commit for an object |
| `moved` | zone changed, or displacement > `displacement_cm` |
| `missing` | unseen for `missing_after_s` (measured from the later of last sighting and the start of this run) **and** for at least `missing_min_frames` consecutive frames |
| `reappeared` | seen again after `missing` |

A brief mis-detection elsewhere (shorter than `commit_after_s`) never moves an
object; this is tested in `tests/test_memory.py`.

## 8. Confidence-based memory updating

Belief $b \in [0,1]$ that the object is at its stored location. Each frame's
evidence is $q = c_{\mathrm{det}} \cdot s_{\mathrm{match}}$.

$$
\begin{aligned}
b &\leftarrow 1 - (1-b)(1-\lambda q) &&\text{re-observed in the same place (noisy-OR)}\\
b &\leftarrow \operatorname{mean}(q_{\mathrm{pending}}) &&\text{location replaced}\\
b &\leftarrow b \cdot 0.5 &&\text{went missing (negative evidence)}
\end{aligned}
$$

When read, belief decays with the time since the object was last seen:

$$
b(t) = b \cdot 2^{-(t - t_{\mathrm{seen}})/T_{1/2}}
$$

With the default $T_{1/2} = 6$ h, "your keys were on the shelf" from this
morning carries less confidence than "five minutes ago". The dashboard fades
map markers with $b(t)$.

## 9. Lost-object search

For a missing object, every zone $z$ gets a probability from a mixture:

$$
P(z) = \alpha P_{\mathrm{last}}(z) + \beta P_{\mathrm{habit}}(z) + \gamma P_{\mathrm{trans}}(z\mid z_{\mathrm{last}}) + \delta P_{\mathrm{hidden}}(z) + \varepsilon P_{\mathrm{vanish}}(z)
$$

* $P_{\mathrm{last}}$: the last committed zone; objects are often just occluded there.
* $P_{\mathrm{habit}}(z) = \frac{n_z + 1}{N + K}$: Laplace-smoothed sighting counts (where this object usually lives).
* $P_{\mathrm{trans}}(z\mid z_\ell) = \frac{n(z_\ell \to z) + 1}{n(z_\ell \to \cdot) + K}$: a first-order Markov model from past `moved` events.
* $P_{\mathrm{hidden}}$: a prior favouring storage zones the camera can't see inside.
* $P_{\mathrm{vanish}}(z) \propto k_z\, e^{-d(z, x_v)/50\,\mathrm{cm}}$: proximity to where the object was last *glimpsed*, with $k_z = 3$ for storage zones. Something that vanished next to a drawer probably went into it.

The weights move with evidence: $\beta$ and $\gamma$ grow with the amount of
history, and $\alpha$ is reduced when the object is marked missing, because the
camera looked there and didn't see it. Each ranked zone carries the reasons
that contributed, which the dashboard shows.
