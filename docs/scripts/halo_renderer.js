const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);
const unit = a => a.map(v => v / Math.hypot(...a));
const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0]
];

const nu = 16, nv = 10;
const sphere = [], triangles = [];

for (let j = 0; j <= nv; j++) {
    const v = Math.PI * j / nv;
    for (let i = 0; i < nu; i++) {
        const u = 2 * Math.PI * i / nu;
        sphere.push([Math.cos(v), Math.sin(v) * Math.cos(u),
                     Math.sin(v) * Math.sin(u)]);
        if (j < nv) {
            const a = j * nu + i;
            const b = j * nu + (i + 1) % nu;
            triangles.push([a, a + nu, b], [b, a + nu, b + nu]);
        }
    }
}

const satelliteMaxCoherence = Math.max(
    ...data.galaxies
        .filter(g => g.group === 1)
        .map(g => g.coherence.at(-1))
);

function orientation(g, fraction) {
    // Visually enhanced orientation response.
    const t = Math.max(0, Math.min(1, fraction));

    if (t === 0) return g.initial;

    const sign = dot(g.initial, g.target) < 0 ? -1 : 1;
    const target = g.target.map(v => sign * v);

    const angle = Math.acos(
        Math.max(-1, Math.min(1, dot(g.initial, target)))
    );

    if (angle < 1e-8 || t === 1) return target;

    return unit(g.initial.map((v, i) =>
        Math.sin((1 - t) * angle) * v
        + Math.sin(t * angle) * target[i]
    ));
}

function mesh(group, central, satelliteIndex) {
    const m = {x: [], y: [], z: [], i: [], j: [], k: []};

    for (const g of data.galaxies) {
        if (g.group !== group) continue;

        const fraction = group === 0
            ? central / 5
            : Math.sqrt(
                g.coherence[satelliteIndex] / satelliteMaxCoherence
            );

        const major = orientation(g, fraction);
        const ref = Math.abs(major[2]) > 0.95 ? [0, 1, 0] : [0, 0, 1];
        const minor = unit(cross(major, ref));
        const third = cross(major, minor);
        const base = m.x.length;

        for (const v of sphere) {
            const xyz = g.position.map((x, i) => x
                + g.axes[0] * v[0] * major[i]
                + g.axes[1] * v[1] * minor[i]
                + g.axes[2] * v[2] * third[i]);
            m.x.push(xyz[0]);
            m.y.push(xyz[1]);
            m.z.push(xyz[2]);
        }

        for (const t of triangles) {
            m.i.push(base + t[0]);
            m.j.push(base + t[1]);
            m.k.push(base + t[2]);
        }
    }
    return m;
}

const centralSlider = document.getElementById("central");
const satelliteSlider = document.getElementById("satellite");
let busy = false;
let rendered = "";
let initialized = false;

async function render() {
    if (busy) return;
    const A = Number(centralSlider.value);
    const s = Math.round(Number(satelliteSlider.value) / 0.00025);
    const key = A + ":" + s;
    if (rendered === key) return;

    busy = true;
    rendered = key;

    try {
        const meshes = [mesh(0, A, s), mesh(1, A, s)];
        const update = {};
        for (const coord of ["x", "y", "z"]) {
            update[coord] = meshes.map(m => m[coord]);
        }
        if (!initialized) {
            for (const index of ["i", "j", "k"]) {
                update[index] = meshes.map(m => m[index]);
            }
        }

        const contributions = data.gg.map((_, i) => [
            2 * A * data.gi_c[i] + A * A * data.ii_cc[i],
            2 * data.gi_s[s][i] + data.ii_ss[s][i],
            2 * A * data.ii_cs[s][i]
        ]);
        const delta = contributions.map(c => c.reduce((sum, v) => sum + v, 0));
        const breakdown = contributions.map((c, i) =>
            c.map(v => 100 * v / data.gg[i]));
        const total = data.gg.map((gg, i) => gg + delta[i]);
        const residual = data.gg.map((gg, i) => 100 * delta[i] / gg);

        await Promise.all([
            Plotly.restyle("halo-plot", update, [0, 1]),
            Plotly.restyle("spectra-plot", {
                y: [total, residual], customdata: [null, breakdown]
            }, [1, 2])
        ]);
        initialized = true;
    } finally {
        busy = false;
        const latest = Number(centralSlider.value) + ":"
            + Math.round(Number(satelliteSlider.value) / 0.00025);
        if (latest !== rendered) requestAnimationFrame(render);
    }
}

function input() {
    document.getElementById("central-value").textContent =
        Number(centralSlider.value).toFixed(1);
    document.getElementById("satellite-value").textContent =
        Number(satelliteSlider.value).toFixed(5);
    requestAnimationFrame(render);
}

centralSlider.addEventListener("input", input);
satelliteSlider.addEventListener("input", input);

async function initialize() {
    if (!window.halosReady || !window.spectraReady) {
        requestAnimationFrame(initialize);
        return;
    }
    await render();
    centralSlider.disabled = false;
    satelliteSlider.disabled = false;
}

initialize();
